import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from mugel.llm.client import Client, load_api_key


class KeyFileTests(unittest.TestCase):
    def test_file_resolution_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'configs').mkdir()
            path=root/'configs/deepseek.local.json'
            with patch('mugel.llm.client.PROJECT_ROOT',root):
                with self.assertRaises(RuntimeError): load_api_key({})
                path.write_text(json.dumps({'api_key':'PASTE_YOUR_DEEPSEEK_API_KEY_HERE'}))
                with self.assertRaises(RuntimeError): load_api_key({})
                path.write_text(json.dumps({'api_key':'  test-only-key  '}),encoding='utf-8-sig')
                self.assertEqual(load_api_key({}),'test-only-key')
                self.assertEqual(load_api_key({'api_key_file':str(path)}),'test-only-key')

    def test_vllm_chat_completions_and_cache(self):
        record = {'transaction_id': 1, 'timestamp': 3}
        pack = {'records': [record], 'target': record, 'as_of': 3, 'candidates': []}
        payload = dict(score=.8, sufficient=True, explanation='fixture', references=[record], paths=[])
        response = dict(model='mugel-aml', choices=[dict(message=dict(content=json.dumps(payload)))])
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {'TEST_VLLM_TOKEN': 'test-token'}):
            client = Client(dict(backend='vllm', base_url='http://127.0.0.1:8000/', model='mugel-aml',
                                 api_key_env='TEST_VLLM_TOKEN'), tmp)
            with patch('mugel.llm.client.urllib.request.urlopen') as send:
                send.return_value.__enter__.return_value.read.return_value = json.dumps(response)
                self.assertEqual(client.score(pack)[0], .8)
                self.assertEqual(client.score(pack)[0], .8)
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, 'http://127.0.0.1:8000/v1/chat/completions')
                self.assertEqual(request.get_header('Authorization'), 'Bearer test-token')
                self.assertEqual(json.loads(request.data)['response_format'], {'type': 'json_object'})
            self.assertEqual(client.stats()['cache_hits'], 1)
            self.assertIsNone(load_api_key({'backend': 'vllm'}))

    def test_tongji_request_and_cache_identity(self):
        record = {'transaction_id': 1, 'timestamp': 3}
        pack = dict(records=[record], target=record, as_of=3, candidates=[])
        payload = dict(score=.8, sufficient=True, explanation='fixture', references=[record], paths=[])
        model = 'DeepSeek-V4.1-Flash'
        response = dict(model=model, choices=[dict(message=dict(content=json.dumps(payload)))])
        with tempfile.TemporaryDirectory() as tmp, patch('mugel.llm.client.PROJECT_ROOT', Path(tmp)):
            config_dir = Path(tmp)/'configs'
            config_dir.mkdir()
            key_file = config_dir/'tongji.local.json'
            options = dict(backend='tongji', model=model, max_tokens=1000)
            with self.assertRaisesRegex(RuntimeError, 'tongji.local.json'):
                load_api_key(options)
            key_file.write_text(json.dumps({'api_key': ''}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'Please fill api_key'):
                load_api_key(options)
            key_file.write_text(json.dumps({'api_key': 'fixture-bearer'}), encoding='utf-8-sig')
            with patch('mugel.llm.client.urllib.request.urlopen') as send:
                send.return_value.__enter__.return_value.read.return_value = json.dumps(response)
                client = Client(options, tmp)
                self.assertEqual(client.score(pack)[1]['status'], 'valid')
                self.assertEqual(client.score(pack)[0], .8)
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, 'https://agi.tongji.edu.cn/v1/chat/completions')
                self.assertEqual(request.get_header('Authorization'), 'Bearer fixture-bearer')
                body = json.loads(request.data)
                self.assertEqual(body['model'], model)
                self.assertEqual(body['temperature'], .7)
                self.assertEqual(body['max_tokens'], 1000)
                self.assertIs(body['stream'], False)
                self.assertNotIn('response_format', body)
                self.assertEqual(json.loads(body['messages'][1]['content']), pack)
                self.assertNotIn('fixture-bearer', next(Path(tmp).glob('*.json')).read_text())
                Client(dict(options, temperature=0), tmp).score(pack)
                self.assertEqual(send.call_count, 2)
            with patch.dict('os.environ', {'TONGJI_API_KEY': 'env-override'}):
                self.assertEqual(load_api_key(dict(options, api_key_env='TONGJI_API_KEY')), 'env-override')

    def test_soleapi_responses_with_existing_key_path(self):
        record = {'transaction_id': 1, 'timestamp': 3}
        pack = dict(records=[record], target=record, as_of=3, candidates=[])
        payload = dict(score=.8, sufficient=True, explanation='fixture', references=[record], paths=[])
        options = dict(backend='soleapi', model='deepseek-v4.1-flash', max_tokens=1000)
        output = [dict(type='reasoning'), dict(type='message', role='assistant',
                   content=[dict(type='output_text',text=json.dumps(payload))])]
        with tempfile.TemporaryDirectory() as tmp, patch('mugel.llm.client.PROJECT_ROOT', Path(tmp)):
            key_file = Path(tmp)/'configs/tongji.local.json'
            key_file.parent.mkdir()
            key_file.write_text(json.dumps({'api_key':'other-provider-fixture'}), encoding='utf-8')
            client = Client(options, Path(tmp)/'cache')
            with patch('mugel.llm.client.urllib.request.urlopen') as send:
                with self.assertRaisesRegex(RuntimeError, 'SoleAPI requires a SoleAPI key'):
                    client.score(pack)
                send.assert_not_called()
                key_file.write_text(json.dumps({'api_key':'sk-sole-fixture'}), encoding='utf-8')
                stream = send.return_value.__enter__.return_value
                stream.read.return_value = json.dumps(dict(status='completed', output=output))
                self.assertEqual(client.score(pack)[0], .8)
                self.assertEqual(client.score(pack)[1]['status'], 'valid')
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, 'https://soleapi.com/v1/responses')
                self.assertEqual(request.get_header('Authorization'), 'Bearer sk-sole-fixture')
                self.assertEqual(request.get_header('User-agent'), 'MuGEL-AML/0.1')
                body = json.loads(request.data)
                self.assertEqual(json.loads(body['input']), pack)
                self.assertEqual(body['max_output_tokens'], 1000)
                self.assertIs(body['stream'], False)
                self.assertNotIn('messages', body)
                stream.read.return_value = json.dumps(dict(status='incomplete', output=output))
                other = Client(dict(options,max_tokens=1600), Path(tmp)/'cache')
                self.assertIsNone(other.score(pack)[0])


if __name__=='__main__': unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from mugel.research.semantic import Client, load_api_key


class KeyFileTests(unittest.TestCase):
    def test_file_resolution_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'configs').mkdir()
            path=root/'configs/deepseek.local.json'
            with patch('mugel.research.semantic.PROJECT_ROOT',root):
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
            with patch('mugel.research.semantic.urllib.request.urlopen') as send:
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


if __name__=='__main__': unittest.main()

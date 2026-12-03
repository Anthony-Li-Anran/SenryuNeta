import json
import tempfile
import unittest
from pathlib import Path

from slm.prepare_online import original_joke
from slm.prepare_online_compact import collect_online
from slm.prepare_round4 import Guard


class FakeEncoding:
    def __init__(self, text):
        self.ids = [ord(char) for char in text]


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return FakeEncoding(text)


class OnlineCorpusTest(unittest.TestCase):
    def test_joke_setup_appears_once(self):
        setup = '同事问我周末想去哪里。'
        ending = '我看了看钱包说想去银行上班。'
        for answer in (ending, setup + ending):
            self.assertEqual(original_joke({'input': setup, 'output': answer}), setup + ending)
        self.assertIsNone(original_joke({'input': setup, 'output': '。。。'}))

    def test_protected_short_punchline_rejected_inside_longer_text(self):
        short = Guard(.8, 18)
        joke = '这个月的工资发下来我已经提前算好了只剩下余额为零'
        short.add_holdout(joke)
        corpus = Guard(.8, 128)
        corpus.additional_holdout = short
        self.assertEqual(corpus.claim('他说：' + joke + '之后走了。', set()), 'short_holdout_overlap')

    def test_labeled_only_online_pool_excludes_cfun(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scored = root/'scored'
            annotated = root/'tseng'
            scored.mkdir()
            annotated.mkdir()
            ccl = {'source': 'ccl', 'source_id': 'ccl/1', 'selection_score': .95,
                   'text': '同事问我为什么总在周一早晨带着两个闹钟来上班，我说这样迟到也能有双倍借口。'}
            cfun = {'source_id': 'cfun/1', 'selection_score': 1.0,
                    'text': '这是一个不应该进入标注优先训练候选的完整笑话文本。'}
            for name, row in (('ccl-vetted.jsonl', ccl), ('cfun-vetted.jsonl', cfun)):
                (scored/name).write_text(json.dumps(row, ensure_ascii=False)+'\n', encoding='utf-8')
            (annotated/'JokeHumorLevel_test.txt').write_text(
                'ID\tContent\tHumorLevel\nheldout\t这是一条独立的测试笑话文本\t5\n', encoding='utf-8')
            (annotated/'JokeHumorLevel_train.txt').write_text(
                'ID\tContent\tHumorLevel\ntrain1\t老板问我为什么带着梯子来公司，我说想把工资看高一点。哈哈\t5\n',
                encoding='utf-8')
            (annotated/'JokeMotivation_train.txt').write_text(
                'ID\tAttack\tTaboo\ntrain1\t0\t0\n', encoding='utf-8')
            guard = Guard(.8, 128)
            guard.additional_holdout = Guard(.8, 18)
            pools = collect_online(
                scored, None, annotated, None, guard, FakeTokenizer(), 0, {}, set(), labeled_only=True
            )

        self.assertEqual(set(pools), {'ccl', 'tseng'})
        self.assertNotIn('cfun', {row['source_stratum'] for rows in pools.values() for row in rows})


if __name__ == '__main__':
    unittest.main()

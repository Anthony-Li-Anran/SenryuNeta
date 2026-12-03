import unittest

from slm.prepare_online import original_joke
from slm.prepare_round4 import Guard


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


if __name__ == '__main__':
    unittest.main()

import unittest

from slm.packing import packed_blocks
from slm.prepare_round4 import Guard, clean_stage


class ExpandedCorpusTests(unittest.TestCase):
    def test_aligned_tail_occupies_exactly_one_block_without_losing_head(self):
        inputs = [{'ids': [1, 2]}, {'ids': [3, 4, 5, 6, 7, 8], 'align_tail': True},
                  {'ids': [9, 10]}]
        blocks = list(packed_blocks(inputs, 4))
        self.assertEqual(blocks, [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]])

    def test_shared_holdout_span_is_blocked_with_other_context(self):
        guard = Guard(.8, 12)
        guard.add_holdout('甲：世代相传一段特别完整的对白内容')
        self.assertEqual(guard.claim('乙：从前有人说世代相传一段特别完整的对白内容后来天亮啦', set()),
                         'heldout_substring')

    def test_clean_stage_keeps_dialogue_and_drops_credits(self):
        lines = ['作者：某某'] + [f'{role}：角色的台词把前面铺垫的场景接续起来了呀。'
                                  for role in ['甲','乙']*10] + ['转载自本站']
        text, turns = clean_stage('\n'.join(lines))
        self.assertEqual(turns, 20)
        self.assertTrue(text.startswith('甲:'))
        self.assertNotIn('转载', text)
        self.assertNotIn('作者', text)

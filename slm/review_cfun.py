"""Record per-item CFunSet checks before the independent quality review."""
import argparse
import re
from pathlib import Path

from .prepare_online import write_rows
from .prepare_online_compact import online_text
from .prepare_round4 import records
from .protocol import normalized


UNSUITABLE = re.compile(
    r'[@＠]|tmd|nnd|尼玛|卧槽|傻逼|[屌吊]丝|[粪屎尿]|裤裆|裙底|脱衣|解开裤子|内裤|性感|'
    r'内衣|陪宿|上床|开房|摸胸|罩杯|干柴烈火|打野战|风尘|卖淫|上吊|乐死你|求赞|'
    r'小三|正房|绿帽|红杏出墙|夜店|澡堂.{0,25}肥皂|小姐.{0,8}(?:便宜|漂亮|多少钱)|'
    r'妓女|\*女|我有胸|你有弟|被窝|结扎|卖精|一晚上\s*[0-9]+|大保健|前列腺|咪咪|鸡鸡|'
    r'要大.{0,5}要粗|忙着拍别的片|厕所|嘘嘘|便便|给.{0,7}一耳光|泥码了个壁|'
    r'老师.{0,12}抽.{0,6}耳光|甩.{0,8}耳光|脸.{0,8}扔去|打死|暴打|'
    r'莫名其妙|如下图|看视频|求转|转发|复制|欢迎关注|本文来自|未经允许', re.I,
)
SETTING = re.compile(r'老师|同事|老板|朋友|学生|小明|孩子|爸爸|妈妈|儿子|公司|学校|考试|同桌|司机|乘客|顾客|店员|快递|外卖')
TURN = re.compile(r'结果|没想到|原来|这才|居然|竟然|这时|没等|这下|只见|哪知|谁知|顿时|突然')
OPEN_END = re.compile(r'(?:有个.{0,8}标准吧|总该.{0,15}吧|你想想吧|你猜吧)[。！!？?…”」』]*$')


def review(row):
    text = online_text(row)
    if text is None:
        return False, 'original corpus cleanup rejected the text'
    if UNSUITABLE.search(text):
        return False, 'contains a listed unsuitable theme or posting residue'
    fragments = [normalized(part) for part in re.split(r'[。！？!?…\n]+', text)]
    substantial = [part for part in fragments if len(part) >= 12]
    if len(substantial) != len(set(substantial)):
        return False, 'contains a repeated sentence'
    if not substantial or len(normalized(text)) > 230:
        return False, 'missing substantial setup or exceeds the short-form limit'
    if not (re.search(r'[:：]', text) and (SETTING.search(text) or re.search(r'[？?]', text))
            or SETTING.search(text) and TURN.search(text)):
        return False, 'no recognizable dialogue or narrated turn'
    if OPEN_END.search(text) or re.search(r'[？?][”’」』）)]*$', text) and not re.search(r'[？?].{8,}[？?][”’」』）)]*$', text):
        return False, 'ends at an unanswered question'
    return True, 'passed automated topic, structure, ending, and repetition checks'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    def decisions():
        for row in records(args.input):
            accepted, reason = review(row)
            yield {'source_id': row['source_id'], 'accepted': accepted, 'reason': reason}

    write_rows(args.output, decisions())


if __name__ == '__main__':
    main()

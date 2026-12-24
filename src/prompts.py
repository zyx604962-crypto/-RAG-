"""提示词模板（对应论文表 4-2 的 P0 / P1 / P2 三个递进对照版本）。"""

from typing import Tuple
from .config import STANDARD_REFUSAL


def build_prompt(version: str, question: str, evidence_text: str = "") -> Tuple[str, str]:
    """返回 (system_prompt, user_prompt)。"""
    v = version.upper()
    if v == "P0":
        return (
            "你是一个课程学习助手。",
            question.strip(),
        )

    if v == "P1":
        return (
            "请结合参考资料回答用户的问题。",
            f"参考资料：\n{evidence_text}\n\n请回答：{question.strip()}",
        )

    if v in ("P2", "P2+T"):
        system_prompt = (
            "你是一名严谨的课程资料查证助手。请严格遵守以下规则：\n"
            "1. 仅依据下方提供的课程片段作答，严禁使用资料以外的常识自行补全数值或结论。\n"
            "2. 每得出一条核心结论，就在句末用对应编号标注来源，格式为 [片段1] 或 [片段2]。\n"
            f"3. 若提供片段无法回答该问题、缺少关键条件或存在矛盾，请直接输出标准拒答句：{STANDARD_REFUSAL}\n"
            "4. 输出格式精炼清晰：分为“结论摘要”与“依据出处”两行。"
        )
        user_prompt = (
            f"【参考片段】\n{evidence_text}\n\n"
            f"【学生提问】\n{question.strip()}\n\n"
            "请严格按规则作答。"
        )
        return system_prompt, user_prompt

    raise ValueError(f"未知的提示词版本: {version}，可选 P0 / P1 / P2 / P2+T")

# -*- coding: utf-8 -*-
"""
插入经 BWiki 全站核实的最新版本副本数据。
数据来源：wiki.biligame.com/sr/ 仲裁一览/幻影一览/混沌回忆/叙事一览
所有字段均来自 BWiki 页面原文，无虚构。
"""
from __future__ import annotations

import pymysql
from db_config import as_pymysql_kwargs

# ========== 经核实的最新版本数据 ==========

VERIFIED_DUNGEONS = [
    # --- 混沌回忆 第041期「值日行动」---
    {
        "dungeon_type": "混沌回忆",
        "level_no": "第041期",
        "boss_name": "值日行动（当期总称）",
        "weakness_element": "（按层数变化）",
        "weakness_path": "",
        "key_mechanic": (
            "【记忆紊流】我方目标施放终结技时造成的暴击伤害提高50%，"
            "施放终结技后为【记忆紊流】增加2段攻击段数，最多叠加20段。"
            "每个轮开始时，【记忆紊流】的每段攻击对随机敌方目标造成1次真实伤害。\n"
            "版本：4.2「如是，众生欢笑不已」\n"
            "持续时间：2026/05/25 04:00 ~ 2026/07/06 03:59\n"
            "特殊敌人：其四永冬灾影、其五星核猎手卡芙卡/飞剑/云骑骁卫彦卿、"
            "其九流浪者/天谴猎手、其十黑潮蚀斧/黑潮蚀刃/可可利亚/月夜天马、"
            "其十二月夜天马"
        ),
        "recommended_team_tags": "终结技;暴击;真实伤害",
        "notes": "来源：BWiki 混沌回忆页（2026-06-09更新）",
        "source_post_id": "bwiki:混沌回忆",
    },

    # --- 虚构叙事 第024期「借虚成真」---
    {
        "dungeon_type": "虚构叙事",
        "level_no": "第024期",
        "boss_name": "借虚成真（当期总称）",
        "weakness_element": "（按节点变化）",
        "weakness_path": "",
        "key_mechanic": (
            "版本：4.3「沉于生者的忘川」\n"
            "持续时间：2026/06/22 04:00 ~ 2026/08/03 03:59\n"
            "【战意机制】施加负面效果时积累战意值，每敌方最多触发10次。\n"
            "【战熄潮平】敌方效果抵抗降低30%，≥4个负面时受伤+20%。\n"
            "【战意汹涌】进入时每负面造成1次固定伤害；期间受伤+50%，"
            "每次陷入负面后1层【沮丧】（全抗-1%，最多20层）。\n"
            "【荒腔走板一·触技】终结技和追加攻击伤害+40%。\n"
            "【荒腔走板二·笑韵】欢愉技后目标陷入【享乐】（受伤+15%），"
            "进入战意汹涌时获得40笑点。\n"
            "【荒腔走板三·变奏】攻击后100%概率降目标防御3%，最多10次。"
        ),
        "recommended_team_tags": "负面效果;战意;欢愉;终结技;追加攻击",
        "notes": "来源：BWiki 叙事一览页（2026-06-22更新）",
        "source_post_id": "bwiki:叙事一览",
    },

    # --- 异相仲裁 第007期「嗡鸣如笑」---
    {
        "dungeon_type": "异相仲裁",
        "level_no": "骑士（一）",
        "boss_name": "骑士关卡一",
        "weakness_element": "（按关卡变化）",
        "weakness_path": "",
        "key_mechanic": (
            "第007期「嗡鸣如笑」 2026/06/01 10:00 ~ 2026/07/14 5:59\n"
            "骑士特性「失能」：进入战斗时，固定降低我方目标50%的能量，"
            "并使我方目标在自身回合外的能量恢复效率降低50%，持续2回合。"
        ),
        "recommended_team_tags": "",
        "notes": "来源：BWiki 仲裁一览页（2026-06-01更新）",
        "source_post_id": "bwiki:仲裁一览",
    },
    {
        "dungeon_type": "异相仲裁",
        "level_no": "骑士（二）",
        "boss_name": "骑士关卡二",
        "weakness_element": "（按关卡变化）",
        "weakness_path": "",
        "key_mechanic": (
            "第007期「嗡鸣如笑」\n"
            "骑士特性「沉毅+」：我方全体目标造成的伤害降低20%，受到的伤害降低10%。"
        ),
        "recommended_team_tags": "",
        "notes": "来源：BWiki 仲裁一览页（2026-06-01更新）",
        "source_post_id": "bwiki:仲裁一览",
    },
    {
        "dungeon_type": "异相仲裁",
        "level_no": "骑士（三）",
        "boss_name": "骑士关卡三",
        "weakness_element": "（按关卡变化）",
        "weakness_path": "",
        "key_mechanic": (
            "第007期「嗡鸣如笑」\n"
            "骑士特性「血嗜」：我方目标回合开始时损失500点生命值，该效果可致命。"
        ),
        "recommended_team_tags": "",
        "notes": "来源：BWiki 仲裁一览页（2026-06-01更新）",
        "source_post_id": "bwiki:仲裁一览",
    },
    {
        "dungeon_type": "异相仲裁",
        "level_no": "王棋关卡",
        "boss_name": "碎星王虫•斯喀拉卡巴兹（拟造）",
        "weakness_element": "火,雷",
        "weakness_path": "",
        "key_mechanic": (
            "第007期「嗡鸣如笑」王棋关卡\n"
            "【血嗜】我方目标回合开始时损失500点生命值，可致命。\n"
            "【破势】敌方每次受击后减伤2%、暴击减伤4%最多叠10层，"
            "受到追加攻击或阿哈时刻结束时降5层。\n"
            "【裁决象限1·捧腹大笑】欢愉度+50%，阿哈时刻开始时+10笑点。\n"
            "【裁决象限2·烈火轰雷】为王虫及召唤物添加火/雷弱点，火雷抗性降低60%。\n"
            "【裁决象限3·破坚摧刚】全体伤害+30%，消灭敌人后额外+3%可叠加。\n"
            "绝境模式：血嗜+(损1000HP)，破势+(减伤3%/暴击6%)。"
        ),
        "recommended_team_tags": "火;雷;追加攻击;欢愉;阿哈时刻",
        "notes": "来源：BWiki 仲裁一览页（2026-06-01更新）",
        "source_post_id": "bwiki:仲裁一览",
    },

    # --- 末日幻影 4.3 第018期「遗忘冽风」---
    {
        "dungeon_type": "末日幻影",
        "level_no": "第018期·难度3-4",
        "boss_name": "迷惘之渊的裁定者",
        "weakness_element": "（按阶段变化）",
        "weakness_path": "",
        "key_mechanic": (
            "4.3「沉于生者的忘川」第018期「遗忘冽风」\n"
            "2026/06/08 04:00 ~ 2026/07/20 03:59\n"
            "【末法余烬】终结技攻击附【爆裂】最多6层，"
            "回合开始或被消灭时根据层数对目标及相邻造成固定伤害。\n"
            "【坚防守备】首领幻影受伤降低50%，弱点击破后行动延后且受伤提高100%。\n"
            "【化整为零】分裂为5只金血忆灵，全部假死后合体。\n"
            "难度3【相生相成】金血忆灵生命提高，二阶段共享生命。\n"
            "难度4【规模效应】敌方越多受伤越低、伤害越高。\n"
            "终焉公理1【沦为笑谈】欢愉伤害后易伤15%。\n"
            "终焉公理2【有机可趁】施加负面后暴击伤害+75%。\n"
            "终焉公理3【望风瓦解】击破伤害+10%，击破后速度+15%。"
        ),
        "recommended_team_tags": "终结技;负面效果;击破;欢愉",
        "notes": "来源：BWiki 幻影一览页（2026-06-09更新）",
        "source_post_id": "bwiki:幻影一览",
    },
    {
        "dungeon_type": "末日幻影",
        "level_no": "第018期·难度3-4",
        "boss_name": "无望冽风的幻灭者",
        "weakness_element": "物理",
        "weakness_path": "",
        "key_mechanic": (
            "4.3「沉于生者的忘川」第018期「遗忘冽风」\n"
            "【坚防守备+】受伤降低60%，弱点击破后受伤提高125%。\n"
            "【阵地转移】杰帕德加入战斗保护首领，首领将弱点转移给召唤物，"
            "召唤物被消灭时首领韧性受额外削减。\n"
            "难度3【逃无可逃】召唤物标记我方，首领单攻后追加攻击。\n"
            "难度4【坚韧之志】敌方全体减伤，但每拥有1个弱点增伤。\n"
            "终焉公理1【披坚执锐】物理伤害+50%，物理抗性降低20%。\n"
            "终焉公理2【喜上眉梢】欢愉伤害+30%，有欢愉命途角色时弱破效率+50%。\n"
            "终焉公理3【可乘之隙】追加攻击和终结技伤害+50%，弱破状态下额外+50%。"
        ),
        "recommended_team_tags": "物理;追加攻击;终结技;欢愉;击破",
        "notes": "来源：BWiki 幻影一览页（2026-06-09更新）",
        "source_post_id": "bwiki:幻影一览",
    },
    {
        "dungeon_type": "末日幻影",
        "level_no": "第018期·星启模式",
        "boss_name": "末日歧途的盗火者",
        "weakness_element": "（按阶段变化）",
        "weakness_path": "",
        "key_mechanic": (
            "4.3「沉于生者的忘川」第018期「遗忘冽风」星启模式\n"
            "【坚防守备】受伤降低50%，弱点击破后受伤提高100%。\n"
            "【镣铐崩解】失去第一层韧性或行动一定次数后进入崩解状态，"
            "改变攻击方式。交替施放【垂死的哽言】（召唤残破容器+蓄力）"
            "和【却是必要的苦难】（强力攻击）。【灾难之力】层数提高攻击段数，"
            "消灭残破容器可削减韧性和灾难之力。"
            "二阶段改为【沉默的悲叹】和【莫因舍弃而哭泣】。"
        ),
        "recommended_team_tags": "击破;召唤物;生存",
        "notes": "来源：BWiki 幻影一览页（2026-06-09更新）",
        "source_post_id": "bwiki:幻影一览",
    },
]


def main() -> None:
    conn = pymysql.connect(**as_pymysql_kwargs(), autocommit=True)
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM endgame_dungeon")
        print(f"[clean] deleted {cur.rowcount} old rows")

        for row in VERIFIED_DUNGEONS:
            cur.execute(
                """
                INSERT INTO endgame_dungeon
                (dungeon_type, level_no, boss_name, weakness_element, weakness_path,
                 key_mechanic, recommended_team_tags, notes, source_post_id, is_active)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
                """,
                (
                    row["dungeon_type"], row["level_no"], row["boss_name"],
                    row["weakness_element"], row["weakness_path"],
                    row["key_mechanic"], row["recommended_team_tags"],
                    row["notes"], row["source_post_id"],
                ),
            )
            print(f"[insert] {row['dungeon_type']} | {row['level_no']} | {row['boss_name'][:30]}")

        cur.execute("DELETE FROM starrail_sync_log")
        for row in VERIFIED_DUNGEONS:
            key = row["source_post_id"]
            cur.execute(
                """
                INSERT IGNORE INTO starrail_sync_log (source_key, source_site, category, subject)
                VALUES (%s, 'bwiki', 'dungeon', %s)
                """,
                (key, f"{row['dungeon_type']}-{row['level_no']}"),
            )

        cur.execute(
            "SELECT dungeon_type, COUNT(*) FROM endgame_dungeon GROUP BY dungeon_type"
        )
        print("\n[summary]")
        for r in cur.fetchall():
            print(f"  {r[0]}: {r[1]} 条")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

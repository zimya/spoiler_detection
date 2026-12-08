#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 数据准备脚本：针对《你的名字》构建零金标泄漏的 Train/Val/Test 划分、
人类金标测试子集，以及 80 条反事实压力测试集（Counterfactual Stress Set）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_LABELED_PATH = Path("data/labeled/all_labeled.csv")
DEFAULT_GOLD_KEY_PATH = Path("data/gold/gold_key_private.csv")
DEFAULT_GOLD_EVAL_PATH = Path("data/gold/gold_evaluated.csv")
DEFAULT_OUT_DIR = Path("data/stage1")
TARGET_MOVIE = "你的名字"


# 40 条含高危“剧透触发词”但实际未剧透的评论（label=0）
TRIGGER_WORD_NON_SPOILERS: list[tuple[str, str]] = [
    ("千万别看评论区剧透，直接去电影院买票就行，新海诚这次节奏太稳了。", "剧透"),
    ("看到海报上的彗星和文案就买票了，画面每一帧都能当壁纸。", "彗星"),
    ("开场前我还以为会有凶手或者悬疑反转，结果被纯爱氛围彻底击中。", "凶手/反转"),
    ("大家都在说后半段反转很神，但我全程光顾着听RADWIMPS的配乐了。", "反转"),
    ("结局响起片尾曲的时候影院里没人起身，光是音乐和画面就已经值回票价。", "结局"),
    ("看完一直沉浸在最后的余韵里，真想失忆一遍再去电影院重新感受一次。", "最后/失忆"),
    ("为了防止被剧透我首映当天早上八点就去看了，果然没有白费早起。", "剧透"),
    ("预告片里那颗彗星划过夜空的镜头就已经美到窒息，大银幕效果更好。", "彗星"),
    ("以前总觉得新海诚只会画风景，这次终于讲好了一个完整的故事。", "故事"),
    ("坐我旁边的女生从后半段一直哭到字幕放完，但我完全没哭是不是太冷血了。", "字幕/后半段"),
    ("不要轻易相信网上的所谓真相解析，自己坐在影院里体验那种震撼才算数。", "真相"),
    ("虽然很多人吹结局多神，但对我来说前二十分钟的日常搞笑部分就已经很戳了。", "结局"),
    ("听说片尾没有彩蛋，但音乐实在太好听，我还是等到灯亮才走。", "彩蛋"),
    ("被朋友安利说有惊天大反转才去看的，可能期待拉太高了，感觉也就中规中矩。", "反转"),
    ("豆瓣评论区简直是重灾区，还好我忍住没点开任何带结局两个字的短评。", "结局"),
    ("时空题材和青春恋爱结合得这么自然，新海诚这回真的拯救了自己以前的口碑。", "时空/拯救"),
    ("看之前被营销号骗得以为是什么毁灭世界的末日大片，其实是青春物语。", "毁灭"),
    ("整部片子关于命运与羁绊的调度非常克制，完全没有刻意煽情的尴尬感。", "命运"),
    ("本来以为只是一部普通的灵魂互换喜剧，没想到后半程情绪张力拉这么满。", "灵魂互换"),
    ("最后字幕滚动的时候全场鼓掌了，这是今年在电影院最难忘的体验之一。", "最后"),
    ("刷到好多说看了会哭死的评价，实际看完觉得更多是温暖和治愈吧。", "哭死"),
    ("彗星、晚霞、电车、神社，新海诚把所有浪漫元素都塞进这两个小时里了。", "彗星"),
    ("谁能想到我一个平时只看凶杀案悬疑片的人，居然被这部动画感动到不行。", "凶杀"),
    ("听说后面有转折，我全程高度紧张盯着屏幕生怕错过细节，其实不用这么紧绷。", "转折"),
    ("重逢啊错过啊本来是最容易拍俗套的命题，但配上这首歌居然一点不腻。", "重逢"),
    ("在影院差点睡着，可能是我不太吃时空奇幻这一套吧，画面确实没得挑。", "时空"),
    ("千万不要二倍速看，前面铺垫的所有小细节到了后面都会让人起鸡皮疙瘩。", "铺垫/后面"),
    ("听说主角差点死了害我揪心了半天，原来气氛渲染得这么抓人。", "死了"),
    ("真相其实没那么复杂，主要是声优的表现力和分镜剪辑把情绪推到了顶点。", "真相"),
    ("为了不剧透给还没看的女朋友，我憋了一路什么剧情都没敢跟她聊。", "剧透"),
    ("很多人在讨论结局算不算强行圆满，我倒觉得只要观众被触动到就够了。", "结局"),
    ("这才是真正的大结局质感，比之前那几部只顾着堆砌旁白的短片强太多了。", "大结局"),
    ("男主配音一开口我就入戏了，后半段情绪爆发那几句台词功底真强。", "后半段/爆发"),
    ("看完最大的感受就是别等失去才后悔，珍惜眼前人吧，哪怕只是普通日常。", "失去"),
    ("网上那些过度解读拯救了谁或者毁灭了什么的文章可以省省了，纯粹看个感动就好。", "拯救/毁灭"),
    ("本来抱着找逻辑漏洞的心态去的，结果后半段根本顾不上挑刺，直接被情绪带走了。", "漏洞/后半段"),
    ("听说有重大伏笔回收，我看完二刷才发现开头那几秒镜头就已经很讲究了。", "伏笔"),
    ("如果生活里真有这样的命运巧合就好了，哪怕只是梦里出现过一面。", "命运"),
    ("片名本身就很有诗意，每次片名出现在屏幕上都觉得鸡皮疙瘩起来了。", "片名"),
    ("没有多余的反派和血腥死亡，只靠时间与思念就撑起了整部片子的戏剧冲突。", "反派/死亡"),
]

# 40 条不含常见“剧透/结局/反转/真相”等明显关键词、但实质泄露关键情节的评论（label=1）
IMPLICIT_SPOILERS: list[tuple[str, str]] = [
    ("手机备忘录一行行消失的时候我浑身发冷，2013年和2016年原来隔着这么深的一道坎。", "三年时间差与备忘录消失"),
    ("在飞驒图书馆翻开那本厚厚的遇难者名册，看到那个熟悉的名字赫然印在纸上，瞬间破防。", "三叶在遇难者名册中"),
    ("原来三年前那个秋天她早就不在人世了，男主手里一直戴着的编绳早就给出了答案。", "三叶三年前已遇难+红绳早送出"),
    ("跑去山顶神体喝下那碗口嚼酒，借着身体里的残存联系再一次回到祭典那天。", "喝口嚼酒穿越回祭典当日"),
    ("黄昏时刻陨石坑边缘那几分钟的擦肩与对视，连写个名字都来不及就被夜色拆散。", "黄昏逢魔之时陨石坑重逢与忘名"),
    ("张开手心看到上面写的不是姓氏而是喜欢你，这五个字比任何情话都让人心碎。", "手心写的是喜欢你而非名字"),
    ("镇长爸爸一开始根本不信女儿的话，直到最后关头才终于同意拉响全镇的警报。", "说服镇长父亲疏散全镇"),
    ("几个高中生为了救大家直接把变电站炸掉，还闯进广播室切掉信号通知全镇撤离。", "炸变电站广播疏散"),
    ("2013年的那场天灾本来带走了五百条人命，偏偏被少年借着她的身体硬生生改写。", "改写2013年五百人遇难历史"),
    ("难怪他一直找不着那个地方，地图上早就变成一片废墟和巨大的陨石湖了。", "糸守町已被陨石砸成废墟"),
    ("直到多年以后两列电车在东京并排驶过，各自推开车门沿着神社台阶奔向彼此。", "多年后东京电车擦肩与神社台阶相认"),
    ("其实三年前她专门坐车去东京找过他，只是那时候他还不认识她，只接过她解下来的红绳。", "三年前去东京送红绳给少年泷"),
    ("夜幕降临的一瞬间记忆全部清空，俩人站在山脊上连自己来这儿干嘛都想不起来。", "逢魔之时结束后双双失忆"),
    ("老奶奶一语道破宫水家的女性世代都会做这种梦，才让少年下定决心再去神体一趟。", "外婆点明宫水家代代换身传统"),
    ("好好的山间小镇在秋日祭典当晚被天外飞石砸中，如果不是提前撤离根本无人生还。", "秋祭当晚陨石坠落毁镇"),
    ("原本以为只是两个高中生在闹别扭断了联系，谁能想到是因为一方早就不在同一个年份。", "断联原因实为相隔三年且一方曾遇难"),
    ("手里握着的红绳突然被他系回少女腕间，下一秒天黑下来，笔直接掉在地上。", "还回红绳后夜幕降临笔掉落"),
    ("几年后他在求职路上总是莫名其妙盯着糸守町的新闻，却偏偏想不起为什么会在意那里。", "成年后只剩对糸守灾害新闻的执念与失忆"),
    ("明明前一天还一起约好去祭典看星星，第二天翻遍档案才发现整个村子早就在三年前被夷平。", "档案揭示村子三年前已毁"),
    ("幸好他靠着手腕上那条编绳一路摸到深山洞穴，不然五百名镇民的性命就彻底没法挽回了。", "靠红绳到神体救下五百镇民"),
    ("少女醒来发现手心那行字，又气又急地跌跌撞撞冲进镇公所跟父亲对峙。", "少女看手心表白后冲去说服父亲"),
    ("两人在山顶互换笔记却怎么都记不住对方的姓氏，只能凭着一股说不清的执念冲向东京地铁。", "忘名后成年在东京重逢"),
    ("外婆带着姐妹俩把嚼碎的米饭供在深山巨石前，没想到那罐发酵的酒竟然成了救命稻草。", "口嚼酒成为穿越救命关键"),
    ("前一半还在东京打工约会，画风一转少年拿着画纸跑到乡下拉面馆打听，老板却说那地方早没了。", "画纸寻镇被告知早已被毁"),
    ("最妙的是前期所有的日历日期其实都藏着猫腻，一个过着2013年星期几，另一个却是2016年。", "日期错位揭示三年时间差"),
    ("虽然避难广播没能保住房屋，但最后新闻里写着奇迹般全员脱险，这一下就把前面的刀子圆回来了。", "新闻宣布居民奇迹般获救"),
    ("少年在山洞滑倒昏迷时看到的那些零碎画面，正是少女当年独自挤电车去新宿认不出他的那一幕。", "喝口嚼酒看见少女当年去新宿找他"),
    ("女生剪短头发跑去东京车站碰运气却被冷落，谁知几年后的他正戴着那根绳子拼命找她。", "剪短发去东京送绳与几年后互寻"),
    ("为了把大家骗到操场避难，两个小伙伴又是放信号又是偷广播，硬是在天灾落下前抢出几分钟。", "朋友协助制造停电与避难广播"),
    ("成年之后在咖啡馆和天桥一次次擦肩而过，却在斜坡台阶上回头问出那句好久不见的问候。", "成年后多次擦肩最终台阶回头相认"),
    ("当他跑去山里神社把剩下的半瓶供酒喝干，才终于赶在石头砸下来之前再一次睁开眼。", "饮供酒赶在陨石坠落前醒来"),
    ("外婆看着眼前举止古怪的孙女突然开口问你是谁，才道出宫水家世世代代都在用梦境替未来的那场灾害做准备。", "外婆点破互换身体是宫水家为应对灾害的世代传统"),
    ("原本那年秋祭之后应该彻底消失在地图上的村子，多亏了父亲最后关头那道疏散命令才活下来。", "父亲下令疏散救下村子"),
    ("天刚擦黑他们明明面对面站着说话，刚一转眼就各自站在三年之隔的空气里大喊。", "黄昏交汇后瞬间回到各自三年后的时空"),
    ("前一天还在抱怨乡下连咖啡馆都没有的少女，其实早就因为彗星碎片连同家人一起上了报纸头版。", "少女与家人原本在遇难名单"),
    ("他一直奇怪为什么手机打不通，等到了飞驒才发现自己记下的那个地名早就从地图上抹掉了。", "手机打不通因镇子早已毁灭"),
    ("最后站在红色栏杆台阶两端同时转身，泪流满面地看着对面那个熟悉又陌生的身影。", "红栏杆台阶重逢相认"),
    ("如果不是少女在最后时刻冲进办公室拍桌子劝说镇长，整个糸守町就真成无人区了。", "少女最后劝服镇长避免灭镇"),
    ("她低头看见手心里那句表白哭得一塌糊涂，转头就咬着牙跑下山去救全镇的人。", "看见手心表白后跑下山救镇民"),
    ("几年后他西装革履地走在东京街头，总觉得自己丢了什么重要的人，直到在车窗里看见那个红绳发带。", "西装成年后在车窗重逢"),
]


def build_counterfactual_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i, (text, cue) in enumerate(TRIGGER_WORD_NON_SPOILERS, start=1):
        rows.append(
            {
                "cf_id": f"CF_T{i:02d}",
                "category": "trigger_word_non_spoiler",
                "comment": text,
                "label": 0,
                "cue": cue,
            }
        )
    for i, (text, cue) in enumerate(IMPLICIT_SPOILERS, start=1):
        rows.append(
            {
                "cf_id": f"CF_I{i:02d}",
                "category": "implicit_spoiler",
                "comment": text,
                "label": 1,
                "cue": cue,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="准备 Stage 1（《你的名字》）数据划分与反事实压力集")
    parser.add_argument("--labeled", type=Path, default=DEFAULT_LABELED_PATH)
    parser.add_argument("--gold-key", type=Path, default=DEFAULT_GOLD_KEY_PATH)
    parser.add_argument("--gold-eval", type=Path, default=DEFAULT_GOLD_EVAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.labeled)
    key_df = pd.read_csv(args.gold_key)
    eval_df = pd.read_csv(args.gold_eval)

    gold_ids = set(key_df["sample_id"].astype(str))
    yn = df[df["movie_name_cn"] == TARGET_MOVIE].copy()
    yn_clean = yn[~yn["sample_id"].astype(str).isin(gold_ids)].copy().reset_index(drop=True)

    assert len(set(yn_clean["sample_id"].astype(str)) & gold_ids) == 0, "Gold sample leaked!"

    # 分层键：同时保证 is_spoiler 与 length_stratum 比例一致
    strat_key = yn_clean["is_spoiler"].astype(str) + "_" + yn_clean["length_stratum"].astype(str)
    train_df, temp_df = train_test_split(
        yn_clean,
        test_size=0.30,
        random_state=args.seed,
        stratify=strat_key,
    )
    temp_strat = temp_df["is_spoiler"].astype(str) + "_" + temp_df["length_stratum"].astype(str)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=args.seed + 1,
        stratify=temp_strat,
    )

    yn_gold = eval_df[eval_df["movie_name_cn"] == TARGET_MOVIE].copy().reset_index(drop=True)
    cf_df = build_counterfactual_df()

    # 确认反事实文本不与数据集中已有评论完全重合
    existing_comments = set(yn["comment"].astype(str))
    cf_overlap = set(cf_df["comment"].astype(str)) & existing_comments
    assert len(cf_overlap) == 0, f"Counterfactual overlap found: {cf_overlap}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.out_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(args.out_dir / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(args.out_dir / "test.csv", index=False, encoding="utf-8-sig")
    yn_gold.to_csv(args.out_dir / "gold_your_name.csv", index=False, encoding="utf-8-sig")
    cf_df.to_csv(args.out_dir / "counterfactual_your_name.csv", index=False, encoding="utf-8-sig")

    print(f"=== Stage 1 数据准备完成 ({TARGET_MOVIE}) ===")
    print(f"原始总样本: {len(yn)} | 已剔除金标: {len(yn) - len(yn_clean)} | 可用样本: {len(yn_clean)}")
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n_pos = int((part["is_spoiler"] == 1).sum())
        print(f"  {name:5s}: {len(part):4d} 条 | pos={n_pos:3d} ({n_pos / len(part) * 100:.2f}%)")
    print(
        f"  gold : {len(yn_gold):4d} 条 | human_pos={int((yn_gold['human_label'] == 1).sum())} "
        f"| gpt_pos={int((yn_gold['gpt_label'] == 1).sum())}"
    )
    print(
        f"  cf   : {len(cf_df):4d} 条 | trigger_non_spoiler={int((cf_df['label'] == 0).sum())} "
        f"| implicit_spoiler={int((cf_df['label'] == 1).sum())}"
    )


if __name__ == "__main__":
    main()

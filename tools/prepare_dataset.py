"""Build bilingual v2 without labels. Preserve v1 in data/legacy/english-v1."""
import json
import sys
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from customerpulse.annotations import fingerprint
from prepare_legacy_dataset import FAMILIES

CHINESE = """
仓库发运|我们对用于发运跟踪的{p}很感兴趣。|我们计划下季度购买{n}个{p}席位。|请下周发送{p}的产品规格表。|我们并不考虑更换现有的条码打印机。
图书馆编目|馆员正在评估{p}是否适合编目工作。|我们打算本月采购{n}套{p}。|能否下周安排一次{p}演示？|编目迁移在去年春天就已经完成。
面包配送|我们希望了解{p}的配送路线功能。|我们将于下个月订购{n}套{p}。|请本周联系路线负责人，讨论{p}。|我们不会采购新的配送车辆。
博物馆藏品|藏品团队想了解{p}可以做什么。|预算已批准，我们决定在2027年第一季度购买{n}套{p}。|麻烦提供{p}的配置清单。|这只是状态通知，无需回复。
酒店前台|我们正在考虑采用{p}处理前台业务。|我们准备下季度下单，购买{n}个{p}席位。|请安排一次简短通话，介绍{p}。|更换平板电脑的采购计划已经取消。
现场维修|技术人员希望进一步了解{p}。|我们已决定下个月采购{n}套{p}。|能否回复{p}的兼容性信息？|昨天收到的报价仅存档，没有新的请求。
学校排课|我们正在评估{p}是否适合排课。|我们计划在2027年第二季度购买{n}个{p}席位。|请提供{p}的无障碍使用指南。|我们没有在评估现有日历的替代产品。
印刷工坊|我们对{p}的工作流功能感兴趣。|我们打算本季度订购{n}套{p}。|可以请您致电讨论{p}试用吗？|上次试用已经结束，不需要跟进。
园艺供应|团队对{p}的库存功能感兴趣。|我们计划下个月采购{n}套{p}。|请提供{n}套{p}的报价。|去年购买的是货架，并不是软件。
自行车租赁|我们想了解{p}如何处理旺季需求。|我们将在2027年第三季度购买{n}个{p}席位。|烦请发来{p}的定价资料。|本邮件中的租赁数量是历史记录，并非订单。
实验室预约|我们正在考察{p}的设备预约功能。|采购预算已预留，我们计划下季度购买{n}套{p}。|请安排{p}的技术演示。|请勿安排销售电话，本邮件仅供存档。
家具设计|设计师正在评估{p}，尚未选定工具。|我们计划本月订购{n}套{p}。|能否发送{p}不同部署方式的比较资料？|我们没有采购额外工作站的计划。
影像档案|我们希望了解{p}在媒体归档中的应用。|我们打算在2027年第四季度购买{n}个{p}席位。|请跟进并提供{p}的存储要求。|之前的回电请求已解决。
活动餐饮|我们对试用{p}来协调预订感兴趣。|我们将于下周购买{n}套{p}。|麻烦分享{p}的上线时间表。|我们现在对新的预订门户不感兴趣。
港口维护|船员正在评估{p}能否用于维护日志。|我们打算下季度采购{n}套{p}。|请在2027-01-15致电讨论{p}。|维护日志中提到的是已经取消的旧计划。
社区剧院|我们正在探索{p}的排练申请管理功能。|我们已经决定下个月订购{n}个{p}席位。|能否提供{p}的权限说明文档？|请勿继续发送舞台灯光宣传册。
包装质检|我们希望考察{p}的质检记录功能。|我们计划在2027年第二季度购买{n}套{p}。|请安排一次{p}演示。|这份质检报告无需您采取行动。
食品合作社|我们正在评估{p}的报表功能。|我们打算本季度购买{n}个{p}席位。|能否安排通话，介绍{p}的数据导出？|目前的系统是两年前采购的。
运动器材|我们开始研究{p}是否适合库存管理。|订单已获授权，我们准备下个月购买{n}套{p}。|请在周五前提供{p}的书面报价。|我们对更换收银终端没有兴趣。
语言中心|协调员希望了解更多关于{p}的信息。|我们打算在2027年第一季度采购{n}个{p}席位。|请联系我方，介绍{p}的数据导入流程。|上个月的演示邀请已经过期。
新能源服务|我们正在比较{p}与现有服务跟踪工具。|我们将于下季度下单购买{n}套{p}。|请回复{p}专家可以开会的时间。|我们没有采购新跟踪硬件的计划。
图书分销|我们想了解{p}是否适合退货柜台。|我们计划下周采购{n}套{p}。|烦请回复{p}的服务等级条款。|之前要求的文件已经收到，无需再提供资料。
陶艺合作社|我们正在认真考虑采用{p}来安排工坊预订。|合作社已经同意本月购买{n}个{p}席位。|能否安排{p}的培训电话？|今年并无购买新窑炉的计划。
志愿者网络|我们希望了解{p}如何管理任务分配。|我们打算在2027年第三季度订购{n}套{p}。|请发送{p}的账号配置说明。|我们之前的求助请求已撤销。
水族馆运营|我们正在考察{p}作为日常日志工具的可行性。|采购团队将于下季度购买{n}个{p}席位。|能否介绍{p}的备份设置？|旧提案中的设备购买计划已被否决。
服装租赁|我们想了解{p}是否支持服装退还管理。|我们计划在2027年第四季度采购{n}套{p}。|请回复并安排一次{p}演示。|我们对续订旧租赁软件不感兴趣。
果园包装|我们对用{p}协调包装班次感兴趣。|我们准备下个月订购{n}套{p}。|麻烦提供{p}的安装指南。|这份账务更新没有询价请求。
公交培训|讲师正在考虑采用{p}管理课程记录。|我们将在本季度购买{n}个{p}席位。|请联系协调员，讨论{p}。|上一封邮件说的是已经完成的采购，并非未来计划。
纺织打样|我们正在研究{p}是否适合追踪样品历史。|我们计划下周购买{n}套{p}。|请跟进{p}的试用权限申请。|我们不会再订购额外的扫描仪。
社区广播|我们对用{p}整理节目申请感兴趣。|我们打算在2027年第二季度购买{n}个{p}席位。|请回复并说明{p}的支持选项。|旧合同不需要回电跟进。
""".strip().splitlines()


def build():
    emails, entries = [], []
    combinations = [(1,), (2,), (3,), (4,), (1, 3), (1, 2), (2, 3), (1, 2, 3), (4, 3), ()]
    for family, (english, chinese) in enumerate(zip(FAMILIES, CHINESE)):
        split = 'train' if family < 18 else 'validation' if family < 24 else 'test'
        for variant, picks in enumerate(combinations):
            language = 'en' if (family + variant) % 2 == 0 else 'zh'
            context, *clauses = (english if language == 'en' else chinese).split('|')
            product_index = (family + variant) % 3
            product = ('Atlas', 'Beacon', 'Cedar')[product_index]
            if language == 'zh' and variant % 3 == 0:
                product = ('阿特拉斯', '灯塔', '雪松')[product_index]
            quantity = 8 + (family * 7 + variant * 3) % 93
            selected = [clauses[i - 1].format(p=product, n=quantity) for i in picks]
            if variant == 6: selected.append(selected[-1])
            if language == 'en':
                intro = f'Hello from the {context.lower()} team.'
                neutral = 'If an order were approved, delivery could take two weeks; no purchase has been approved or requested.'
                closing = 'Regards, operations desk'
            else:
                intro = f'您好，这里是{context}团队。'
                neutral = '只有预算获批才可能采购，目前尚无采购决定，也无需回复。'
                closing = '此致，运营团队'
            if variant == 8: intro += ' Update ✅ — 你好' if language == 'en' else ' 更新 ✅ — Hello'
            body = intro + '\n\n' + '\n'.join(selected or [neutral])
            body += f'\nReference: CP-{family+1:02d}-{variant+1:02d}.\n{closing}'
            eid = f'CP{len(emails)+1:03d}'
            emails.append(dict(email_id=eid, customer_id=f'ORG{family+1:02d}',
                               date=f'2026-{9+variant//5:02d}-{1+(family+variant)%28:02d}',
                               subject=f'{context}: correspondence {variant+1}', body=body))
            entries.append(dict(email_id=eid, split=split, scenario_family=f'F{family+1:02d}', language=language))
    assert len(emails) == 300 and Counter(e['language'] for e in entries) == {'en': 150, 'zh': 150}
    target = ROOT / 'data/research'
    target.mkdir(parents=True, exist_ok=True)
    (target/'emails.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in emails),encoding='utf-8')
    manifest = dict(dataset_id='customerpulse-bilingual-300',version='2.0.0',fingerprint=fingerprint(emails),
                    description='Fictional English and Chinese business correspondence; no real customer data.',
                    split_policy='30 customer/scenario families; 18 train, 6 validation, 6 test. Five messages per language per family. Related variants never cross splits.',
                    split_counts={'train':180,'validation':60,'test':60}, languages=['en','zh'], entries=entries)
    (target/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Prepared bilingual v2: 150 English + 150 Chinese emails, without labels.')


if __name__ == '__main__':
    build()

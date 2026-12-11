"""Build the versioned carbon-materials corpus and scenario-authored references.

All companies, messages, specifications and transactions are fictional. Reference
spans are assigned while writing scenarios, not inferred from evaluated models.
They have not been independently adjudicated. No real customer email is included.
"""
import json
import sys
from pathlib import Path
from collections import Counter
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from customerpulse.annotations import fingerprint, make_document, validate_document
from customerpulse.schemas import Email, CATEGORIES
from customerpulse.preprocessing import sentences

# Six training phrasings, three validation phrasings, three held-out phrasings.
# Templates are separated before experimentation; paired languages stay together.
BANKS = {
'product_interest': [
('We are interested in {p} for {use}; do you supply this material?', '我们对用于{use}的{p}感兴趣，请问贵司是否供应这种材料？'),
('I found your website while sourcing {p}; could you tell me whether you carry it?', '寻找{p}供应商时看到了贵司网站，想了解是否有这种材料？'),
('Do you sell {p} suitable for {use} by any chance?', '请问贵司销售适用于{use}的{p}吗？'),
('We are evaluating {p} for {use} and would like to learn about available grades.', '我们正在评估{p}在{use}中的适用性，希望了解可供牌号。'),
('Our team is looking for a supplier of {p} and wants to understand your specifications.', '我们正在寻找{p}供应商，想了解贵方产品规格。'),
('Can you supply {p} for {use}, and is a technical data sheet available?', '贵方能否供应{use}用{p}，是否有技术数据表可供了解？'),
('We came across your company online and wonder whether {p} is in your product range.', '我们在网上了解到贵司，想问一下贵方产品中是否包括{p}。'),
('Our materials team is considering {p} for {use}; which grades do you offer?', '材料团队正在考虑将{p}用于{use}，贵方有哪些牌号可供选择？'),
('I am exploring sources of {p} and would appreciate details of its particle size and carbon content.', '我正在寻找{p}货源，希望了解其粒径和固定碳指标。'),
('Are you a manufacturer or stockist of {p} for {use}?', '请问贵方是{use}用{p}的生产厂家或供货商吗？'),
('Before qualifying a new source, we want to establish whether you can provide {p}.', '在新供应商准入前，我们想先确认贵司是否能提供{p}。'),
('We have not worked together before; could your {p} be a fit for {use}?', '此前尚未合作，请问贵方{p}是否适合{use}？')],
'quote_request': [
('Please send a quotation for {n} tonnes of {p}, delivered to {port}.', '请提供{n}吨{p}运至{port}的报价。'),
('Could you quote your price per tonne for {p} in one-tonne bags?', '能否报一下吨袋包装{p}的每吨价格？'),
('We need a written price offer for {n} metric tons of {p}.', '我们需要{n}公吨{p}的书面报价。'),
('What would {n} tonnes of {p} cost including freight to {port}?', '包括运至{port}的运费，{n}吨{p}一共多少钱？'),
('Please share your price list for {p} and any volume discounts.', '请发送{p}价格表及批量采购的折扣价格。'),
('Can you price a {n}-tonne lot of {p} on an FOB basis?', '可以按FOB条款为{n}吨{p}报个价吗？'),
('We would appreciate a formal commercial quotation for {n} tonnes of {p}.', '烦请出具{n}吨{p}的正式商务报价。'),
('Please let us have the unit price and freight charge for {p} to {port}.', '请告知{p}运至{port}的单价和运费。'),
('How much would you charge for {n} tonnes of {p} under these terms?', '按这些条件采购{n}吨{p}，贵方收费多少？'),
('Kindly furnish an itemized offer stating the selling price of {p}.', '敬请提供列明{p}销售价格的分项报价单。'),
('We request your best delivered pricing on a {n} tonne consignment of {p}.', '现询{n}吨{p}的最优到货价格。'),
('Would you calculate a commercial cost estimate for {n} tonnes of {p}?', '可否测算{n}吨{p}的商务价格方案？')],
'purchase_plan': [
('We plan to buy {n} tonnes of {p} next month.', '我们计划下个月购买{n}吨{p}。'),
('We intend to purchase {n} tonnes of {p} next quarter; the order will be issued later.', '我们打算下季度采购{n}吨{p}，正式订单稍后发出。'),
('Management has approved our plan to procure {n} metric tons of {p} next month.', '管理层已批准下个月采购{n}公吨{p}的计划。'),
('We have decided to purchase {n} tonnes of {p} for the next production cycle.', '我们已决定为下一生产周期购买{n}吨{p}。'),
('Our procurement team will buy {n} tonnes of {p} next quarter after the planned shutdown.', '采购团队将在计划停工后的下季度购买{n}吨{p}。'),
('We are preparing to purchase {n} tonnes of {p} under the approved budget next month.', '我们准备按已批准预算于下个月采购{n}吨{p}。'),
('A future purchase of {n} tonnes of {p} is included in our approved procurement schedule.', '我们已批准的采购安排包括后续购买{n}吨{p}。'),
('Funds are allocated and we intend to buy {n} tonnes of {p} for next quarter.', '资金已经落实，我们打算下季度购买{n}吨{p}。'),
('Our team has committed to purchasing {n} tonnes of {p} in the coming month.', '我们团队已决定在下个月采购{n}吨{p}。'),
('We have earmarked a budget for acquiring {n} tonnes of {p} later this year.', '我们已预留预算，拟于今年稍后购入{n}吨{p}。'),
('The approved next-quarter sourcing plan calls for a purchase of {n} tonnes of {p}.', '获批的下季度采购计划明确安排购入{n}吨{p}。'),
('We have settled on a future procurement of {n} tonnes of {p}; the formal order is still to follow.', '我们已确定后续采购{n}吨{p}，正式订单另行发送。')],
'order_placement': [
('We hereby place a firm order for {n} tonnes of {p}.', '我们现正式下单购买{n}吨{p}。'),
('Please process our confirmed order for {n} tonnes of {p} now.', '请立即处理我们已确认的{n}吨{p}订单。'),
('The signed purchase order for {n} metric tons of {p} is attached for fulfillment.', '已签署的{n}公吨{p}采购单已附，请按单履行。'),
('We are submitting purchase order {po} for {n} tonnes of {p} today.', '我们今天正式提交采购单{po}，订购{n}吨{p}。'),
('Please accept this binding order for {n} tonnes of {p}.', '请接受这份{n}吨{p}的正式订单。'),
('Our purchase order {po} for {n} tonnes of {p} is confirmed; please release the shipment.', '我们购买{n}吨{p}的采购订单{po}现已确认，请安排发货。'),
('This email confirms our firm purchase of {n} tonnes of {p} for immediate dispatch.', '本邮件确认正式采购{n}吨{p}，请立即发运。'),
('You are authorized to fulfill the enclosed signed order for {n} tonnes of {p}.', '我们现授权贵方履行随附的{n}吨{p}已签订单。'),
('Release {n} tonnes of {p} against our attached purchase confirmation {po}.', '请依据随附采购确认书{po}交付{n}吨{p}。'),
('Treat this message as our binding instruction to supply {n} tonnes of {p} under order {po}.', '请将本邮件视为订单{po}项下供应{n}吨{p}的正式履约指令。'),
('We formally order {n} tonnes of {p} on the agreed terms, effective today.', '我们按议定条款正式订购{n}吨{p}，即日起生效。'),
('The executed purchase contract for {n} tonnes of {p} is released to you for delivery.', '已签署的{n}吨{p}采购合同现交贵方执行交货。')],
'complaint': [
('We are disappointed: the latest {p} lot has excessive ash and fails our agreed specification.', '我们很不满意，最新一批{p}灰分超标，不符合约定规格。'),
('The bags of {p} arrived torn and contaminated; this is unacceptable.', '交付的{p}包装袋破损且材料受到污染，这让我们无法接受。'),
('We are writing to complain about the late delivery of {p}, which has stopped our line.', '我们写信投诉{p}延迟交付，已导致产线停工。'),
('You overcharged us for the last {p} delivery and the invoice is still incorrect.', '上一批{p}多收了费用，发票金额至今仍有错误。'),
('The delivered {p} is out of specification and the quality issue remains unresolved.', '交付的{p}不符合规格，质量问题仍未解决。'),
('Our laboratory found excess moisture in {p}; we cannot accept this defective batch.', '实验室发现{p}水分超标，我们无法接受这批不合格材料。'),
('The particle size of your {p} shipment is outside the agreed range, disrupting production.', '贵方{p}来货粒径超出约定范围，已经影响生产。'),
('We object to the unexplained shortage in the delivered weight of {p}.', '我们对{p}交货重量短缺且无合理说明提出异议。'),
('Your {p} shipment missed the confirmed delivery date again and we are dissatisfied.', '贵方{p}又未在确认的交期内送达，我们对此不满意。'),
('The persistent contamination in supplied {p} constitutes a serious quality grievance.', '所供{p}持续存在污染问题，我们就此提出严重质量申诉。'),
('Our receiving inspection rejected the {p} lot because its carbon content is below contract.', '来料检验因含碳量低于合同要求拒收了这批{p}。'),
('The unresolved discrepancy in the {p} invoice has exhausted our patience.', '关于{p}发票的差错迟迟未解决，我们已经失去耐心。')],
'follow_up': [
('Please follow up on the {p} sample we requested last week and confirm its dispatch status.', '请跟进我们上周申请的{p}样品并告知寄送进展。'),
('Could you update us on our earlier {p} inquiry? We have not received a response.', '能否更新我们此前{p}询问的处理进展？我们尚未收到回复。'),
('We are checking back on the {p} quotation requested on Monday; when can we expect your reply?', '我们再次询问周一申请的{p}报价进展，何时可以回复？'),
('Please send the tracking number for the {p} shipment already arranged under order {po}.', '请发送订单{po}项下已安排发运的{p}物流单号。'),
('Can you confirm the status of the {p} certificate promised during our last call?', '能否确认上次通话承诺的{p}证书目前进展？'),
('Following up on our previous email about {p}: please let us know the next step.', '跟进上一封关于{p}的邮件，请告知后续进展。'),
('We are still awaiting your answer to our earlier {p} sample request; could you get back to us?', '此前提出的{p}样品请求仍未收到答复，能否回复一下进展？'),
('Please advise how the {p} delivery discussed last week is progressing.', '请告知上周讨论的{p}交付安排进展如何。'),
('This is a reminder about the pending {p} test report you agreed to send.', '提醒一下，您此前答应发送的{p}检测报告仍在等待中。'),
('May we have a progress briefing on the outstanding {p} request from our last conversation?', '关于上次沟通中尚待处理的{p}请求，烦请告知进度。'),
('We would appreciate a response to the {p} query sent earlier this month.', '我们希望收到本月早些时候发送的{p}问题的回复。'),
('Has the agreed {p} sample shipment moved forward since our previous exchange?', '此前沟通约定的{p}样品寄送是否已有进展？')],
'regular': [
('The {p} inspection report is attached for your records; no action is required.', '{p}检验报告已附，仅供存档，无需采取行动。'),
('Last year we planned to buy {n} tonnes of {p}, but that plan was cancelled and no new purchase is planned.', '去年计划购买{n}吨{p}，该计划已取消，本次没有新的采购安排。'),
('Our former complaint about {p} has been fully resolved; this is only an acknowledgment.', '此前有关{p}的投诉已完全解决，本邮件仅确认收悉。'),
('If a future trial succeeds, we might consider buying {p}; no sourcing decision or request is being made now.', '如果今后试验成功，也许会考虑购买{p}，目前尚无采购决定，本邮件不提出请求。'),
('We are not requesting a quote for {p}; the old price sheet is included only for filing.', '我们并非为{p}询价，旧价格表仅供存档。'),
('The {p} shipment arrived and the transaction is complete; no reply is needed.', '{p}货物已收到，交易已经完成，无需回复。'),
('For information only, the historical {p} order is closed and creates no outstanding action.', '仅作通知，{p}历史订单已经结清，不产生待办事项。'),
('We no longer intend to purchase {p}; the earlier draft request has been withdrawn.', '我们不再打算采购{p}，此前的草拟请求已经撤销。'),
('The previously discussed {p} trial has finished; these meeting minutes are for records only.', '此前讨论的{p}试验已经结束，会议纪要仅供存档。'),
('This routine acknowledgment closes the archived {p} correspondence without a further request.', '本例行确认用于结束{p}历史邮件串，无后续请求。'),
('The {p} quality grievance was settled in full and there is nothing further to investigate.', '{p}质量争议已经全部解决，无需继续调查。'),
('For background, our old {p} procurement proposal was rejected and will not proceed.', '补充背景，旧{p}采购提案已经否决，不会继续推进。')],
'junk': [
('Congratulations, lottery winner: send an advance fee to claim your cash prize.', '恭喜您成为幸运中奖者，请先支付手续费领取现金大奖。'),
('Claim your jackpot now by disclosing your bank password to our prize agent.', '请向领奖代理提供银行密码，立即领取中奖奖金。'),
('This unsolicited bulk investment promotion guarantees huge profits with no risk.', '这是一封群发投资广告，保证无风险获取巨额收益。'),
('You won a contest you never entered; pay the release fee to collect millions.', '您在未报名的抽奖中中了大奖，请缴纳放款费领取巨款。'),
('Click this prize link and enter your account credentials to receive a surprise reward.', '立即点击领奖链接并填写账户凭据以领取意外奖励。'),
('Our mass mailing promises overnight riches if you wire the activation payment.', '本群发推广承诺只要汇入激活款就能一夜暴富。'),
('An unexpected fortune awaits; transfer a processing deposit to unlock the winnings.', '一笔意外巨款等待领取，请转账支付处理押金解锁奖金。'),
('You have been randomly awarded millions; disclose your banking login to collect.', '您被随机选中获赠巨款，请提供银行登录凭据领取。'),
('This unsolicited message offers risk-free investment returns after an upfront payment.', '这封陌生群发邮件承诺预付费用后获得无风险投资回报。'),
('A secret sweepstakes selected your address; surrender bank credentials to redeem the windfall.', '秘密抽奖已选中您的邮箱，请交出银行凭据兑取横财。'),
('A fabricated beneficiary notice demands a release payment before delivering a fortune.', '伪造的受益人通知要求先支付放款费才交付巨额遗产。'),
('Random recipient, pay our prize office today and reveal your login codes to receive instant wealth.', '随机收件人，请今天向领奖处付款并提供登录验证码，即可获得即时财富。')]
}

# Industry and material values are metadata, not classification features or labels.
INDUSTRIES = [
('brake_pads', 'brake pad manufacturing', '刹车片制造', 'friction formulations', '摩擦材料配方', [('flake graphite','鳞片石墨'),('synthetic graphite','人造石墨'),('graphite powder','石墨粉')]),
('recarburizers', 'recarburizer blending', '增碳剂加工', 'carbon additive blends', '增碳剂配料', [('graphitized petroleum coke','石墨化石油焦'),('calcined petroleum coke','煅烧石油焦'),('carbon additive','增碳剂')]),
('metal_smelting', 'metal smelting', '金属冶炼', 'furnace carbon adjustment', '炉内碳含量调整', [('graphitized petroleum coke','石墨化石油焦'),('carbon additive','增碳剂'),('synthetic graphite','人造石墨')]),
('specialty_materials', 'specialty materials development', '特种材料研发', 'conductive composite trials', '导电复合材料试验', [('graphite powder','石墨粉'),('flake graphite','鳞片石墨'),('synthetic graphite','人造石墨')]),
('drilling', 'drilling fluid preparation', '钻井液配制', 'drilling fluid trials', '钻井液试验', [('graphite powder','石墨粉'),('flake graphite','鳞片石墨'),('synthetic graphite','人造石墨')]),
('foundry', 'iron foundry operations', '铸造生产', 'cast iron production', '铸铁生产', [('carbon additive','增碳剂'),('graphitized petroleum coke','石墨化石油焦'),('calcined petroleum coke','煅烧石油焦')]),
]
CASES = [('product_interest',), ('quote_request',), ('purchase_plan',), ('order_placement',), ('complaint',), ('follow_up',), ('product_interest','follow_up'), ('purchase_plan','quote_request'), ('regular',), ('junk',)]
PORTS = [('Houston','休斯顿'),('Rotterdam','鹿特丹'),('Qingdao','青岛'),('Singapore','新加坡'),('San Francisco','旧金山'),('Busan','釜山')]
NAMES = ['Alder','Birch','Cove','Dune','Elm','Fern','Grove','Heath','Iris','Juniper']

def split_for(group):
    local = group % 10
    return 'train' if local < 6 else 'validation' if local < 9 else 'test'

def build():
    emails, entries, references = [], [], []
    for industry_index, (industry, sector_en, sector_zh, use_en, use_zh, products) in enumerate(INDUSTRIES):
        for local in range(10):
            group = industry_index * 10 + local
            split = split_for(group)
            # Every held-out industry uses a reserved formulation (not inspected for tuning).
            wording = local if local < 9 else 9 + industry_index % 3
            company = f'{NAMES[local]} {sector_en.title()}'
            for variant, cats in enumerate(CASES):
                lang = 'en' if (group + industry_index + variant) % 2 == 0 else 'zh'
                li = int(lang == 'zh')
                p = products[(group + variant) % len(products)][li]
                n = (12, 25, 40, 65, 100, 150)[(group + variant) % 6]
                port = PORTS[(industry_index + variant) % 6][li]
                po = f'PO-{7000+group*10+variant}'
                args = dict(p=p, n=n, port=port, po=po, use=(use_en,use_zh)[li])
                prefix = (f'Hello,\n\nI work in purchasing at {company}. Our business is {sector_en}.\n',
                          f'您好，\n\n我是材料业务组{group+1}的采购联系人，我们从事{sector_zh}。\n')[li]
                if variant == 6 and group % 3 == 0: prefix += 'Update ✅\n'
                blocks = []
                for cat in cats:
                    # Multi-intent follow-ups concern an existing sample, independently of the new material inquiry.
                    blocks.append((cat, BANKS[cat][wording][li].format(**args)))
                if variant == 0:
                    volumes = [
                        (f'We need roughly {n} tons per month, shipped to {port}, on a three-month basis.', f'我们的预计用量约为每月{n}吨，运至{port}，按三个月周期测算。'),
                        (f'For planning context, monthly consumption could be around {n} tonnes.', f'作为需求背景，月用量可能在{n}吨左右。'),
                        (f'The application could consume {n} tonnes monthly; these figures are indicative.', f'该应用月耗量可能为{n}吨，这些数字只是估算。')]
                    closings = [
                        ('If you supply this material and are interested in doing business with us, please reply so we can discuss the details.', '如果贵司供应这种材料且有意合作，请回复本邮件，我们可以进一步讨论细节。'),
                        ('If this is within your range, let us know and we can talk further.', '如在贵方供货范围内，烦请告知，以便继续洽谈。'),
                        ('A response would help us understand whether there is a fit for an initial discussion.', '您的回复将帮助我们判断是否适合进行初步接洽。')]
                    blocks.extend([(None, volumes[local % 3][li]), (None, closings[local % 3][li])])
                elif variant not in (8, 9):
                    blocks.append((None, ('Our records refer to sealed bags and batch traceability.', '内部记录涉及密封包装及批次追溯。')[li]))
                if variant == 5 and group % 4 == 0:
                    blocks.insert(1, blocks[0])  # Repeated exact sentences have distinct offsets.
                suffix = ('\n\nBest regards,\nMaterials purchasing team', '\n\n此致\n材料采购组')[li]
                body = prefix + '\n'.join(text for _, text in blocks) + suffix
                eid = f'CP{group*10+variant+1:03d}'
                subject = (f'{products[(group+variant)%len(products)][0]} / {company}', f'{p} / 材料业务组{group+1}')[li]
                email = Email(eid, f'ORG{group+1:02d}', f'2026-11-{1+(group+variant)%28:02d}', subject, body)
                evidence, cursor = [], len(prefix)
                for cat, text in blocks:
                    if cat:
                        for sentence, a, b in sentences(text):
                            evidence.append(dict(category=cat,text=sentence,start=cursor+a,end=cursor+b))
                    cursor += len(text) + 1
                emails.append(email)
                entries.append(dict(email_id=eid, split=split, scenario_family=f'CARBON-{group+1:02d}', language=lang, industry=industry))
                references.append(dict(email_id=eid,status='complete',labels=list(cats),evidence=evidence,no_need=False,
                    notes='Scenario-authored reference; independent review pending. Initial sourcing volumes and courtesy replies do not establish additional intents.'))
    assert Counter(r['split'] for r in entries) == dict(train=360,validation=180,test=60)
    assert Counter(r['language'] for r in entries) == dict(en=300,zh=300)
    labels = {r['email_id']:r['labels'] for r in references}
    for split in ('train','validation','test'):
        for category in CATEGORIES:
            counts = Counter(r['language'] for r in entries if r['split']==split and category in labels[r['email_id']])
            assert counts['en'] == counts['zh'] and counts['en'] > 0, (split,category,counts)
    manifest = dict(dataset_id='customerpulse-carbon-materials-600',version='4.0.1',fingerprint=fingerprint([asdict(e) for e in emails]),
        languages=['en','zh'],categories=list(CATEGORIES),industries=[r[0] for r in INDUSTRIES],split_counts=dict(train=360,validation=180,test=60),
        split_policy='60 customer/scenario groups; 10 per industry, 6 train / 3 validation / 1 test. Five English and five Chinese messages per group. Wording banks separated by split; paired translations never cross splits.',
        annotation_protocol='Reference labels and exact spans authored alongside fictional scenarios. No evaluated-model predictions used. Independent review pending. Blank annotator provided for review.',
        intent_policy='Initial availability/specification inquiries are product_interest. Indicative volume is not purchase commitment. Courtesy replies are not follow_up. Pricing requires explicit price requests. Follow_up requires an existing unresolved exchange or transaction.',
        limitation='Controlled templated synthetic corpus; related structures remain across splits. Validation search may overfit. Scores do not establish real-enterprise email performance or independent human verification.',entries=entries)
    doc = make_document(emails, manifest); doc['annotations'] = references
    validate_document(doc, emails, manifest)
    out = ROOT/'data/research'; out.mkdir(parents=True,exist_ok=True)
    (out/'emails.jsonl').write_text(''.join(json.dumps(asdict(e),ensure_ascii=False)+'\n' for e in emails),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'annotations.blank.json').write_text(json.dumps(make_document(emails,manifest),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ROOT/'data/annotations/annotations.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Prepared 600 carbon-materials emails: 300 EN / 300 ZH; 360 / 180 / 60; six industries.')

if __name__ == '__main__':
    build()

"""Build the single eight-category corpus and explicit author reference annotations.

The original 300 messages are retained verbatim. New references are authored with
scenario sentences, not inferred by any evaluated model. This controlled corpus
is not independently adjudicated real email.
"""
import json
import sys
from pathlib import Path
from collections import Counter
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from customerpulse.annotations import fingerprint, make_document, validate_document
from customerpulse.schemas import Email, CATEGORIES
from customerpulse.preprocessing import sentences

# Rows 0-5 supply training wording, 6-8 validation wording, 9 test wording.
BANKS={
'quote_request':[
('Please send a quote for {n} {p} licenses.','请提供{n}套{p}的报价。'),
('Could you provide your pricing for {n} {p} seats?','能否提供{n}个{p}席位的价格？'),
('We need a written quotation for {n} {p} units.','我们需要{n}套{p}的书面报价。'),
('Please share a price list for {p} and the cost of {n} licenses.','请发送{p}的价格表及{n}套许可的费用。'),
('Can you quote the total price for {n} {p} seats?','可以报一下{n}个{p}席位的总价吗？'),
('Would you email us a discounted quote for {n} {p} licenses?','麻烦发来{n}套{p}许可证的折扣报价。'),
('What would {n} {p} licenses cost including setup?','{n}套{p}加上安装费用一共多少钱？'),
('May we have a formal cost estimate for {n} {p} seats?','烦请估算{n}个{p}席位的正式采购费用。'),
('Please price an option covering {n} {p} users for us.','请为我们测算{n}人使用{p}的报价方案。'),
('Kindly furnish an itemized commercial offer for {n} {p} licenses.','敬请出具{n}套{p}许可的分项商务报价单。')],
'order_placement':[
('Please process our order for {n} {p} licenses now.','请立即处理我们购买{n}套{p}的正式订单。'),
('We hereby place an order for {n} {p} seats.','我们现正式下单购买{n}个{p}席位。'),
('Our purchase order for {n} {p} units is confirmed.','我们购买{n}套{p}的采购订单现已确认。'),
('Please accept this confirmed order for {n} {p} licenses.','请接受这份已确认的{n}套{p}许可订单。'),
('We are submitting the purchase order for {n} {p} seats today.','我们今天正式提交{n}个{p}席位的采购单。'),
('The signed purchase order for {n} {p} licenses is attached for fulfillment.','已签署的{n}套{p}采购单已附，请按单履行。'),
('You have our authorization to fulfill this purchase of {n} {p} units.','我们现授权贵方履行这笔{n}套{p}的采购。'),
('Treat this email as our binding purchase instruction for {n} {p} licenses.','请将本邮件视为采购{n}套{p}许可的正式指令。'),
('Release {n} {p} seats against the purchase confirmation enclosed.','请依据随附采购确认书交付{n}个{p}席位。'),
('This message confirms our firm order of {n} {p} licenses for immediate fulfillment.','本邮件确认即时履行的{n}套{p}许可实盘订单。')],
'complaint':[
('We are disappointed because {p} keeps crashing during normal use.','我们很不满意，{p}在正常使用时一直崩溃。'),
('The delivered {p} units are damaged and this is unacceptable.','交付的{p}设备存在损坏，这让我们无法接受。'),
('I am writing to complain about repeated {p} service failures.','我写信投诉{p}服务反复发生故障。'),
('We were overcharged for {p} and the incorrect bill is unacceptable.','我们购买{p}被多收费了，这份错误账单无法接受。'),
('Our {p} installation is not working and the issue remains unresolved.','我们的{p}安装后无法使用，问题仍未解决。'),
('The late delivery of {p} has disrupted our work and we are dissatisfied.','{p}延迟交付影响了工作，我们对此不满意。'),
('The persistent defects in {p} have exhausted our patience.','{p}持续存在的缺陷已经耗尽了我们的耐心。'),
('Your {p} service has fallen well below the standard we paid for.','贵方{p}服务远低于我们付费约定的标准。'),
('We object to the recurring outages affecting our {p} accounts.','我们对{p}账户持续遭遇停机提出异议。'),
('The recurring malfunction of {p} constitutes a serious service grievance.','{p}屡次失灵构成了我们对服务质量的严重申诉。')],
'junk':[
('Congratulations, lottery winner: click now to claim your cash prize.','恭喜您成为幸运中奖者，请立即点击领取现金大奖。'),
('Claim your jackpot today by sending an advance processing fee.','请先支付手续费，立即领取今天的中奖奖金。'),
('This unsolicited bulk promotion guarantees huge profits with no risk.','这是一封群发广告，保证无风险获取巨额收益。'),
('You won a prize in a contest you never entered; pay the release fee now.','您在未报名的抽奖中中了大奖，请立即缴纳领奖费。'),
('Click this prize link and enter your password to claim a reward.','立即点击领奖链接并填写密码以领取奖励。'),
('Our mass mailing promises guaranteed investment returns overnight.','本群发推广保证一夜之间获得高额投资收益。'),
('An unexpected fortune awaits you if you wire the activation payment.','只要汇入激活款，一笔意外巨款就等着您领取。'),
('You have been randomly awarded millions; disclose your bank credentials to collect.','您被随机选中获赠巨款，请提供银行登录凭据领取。'),
('This unsolicited message offers instant riches after a small unlock payment.','这封陌生群发邮件承诺支付少量解锁费即可暴富。'),
('A secret sweepstakes selected your address; surrender account credentials to redeem the windfall.','秘密抽奖已选中您的邮箱，请交出账户凭据兑取横财。')],
'regular':[
('The {p} meeting minutes are attached for your records; no action is required.','{p}会议纪要已附，仅供存档，无需采取行动。'),
('This is a routine update confirming that the {p} maintenance is complete.','这是一则例行通知，确认{p}维护已经完成。'),
('We received the {p} report and are filing it without requesting a response.','我们已收到{p}报告，仅作归档，无需回复。'),
('The historical {p} order was completed last year and no new order is being placed.','去年的{p}历史订单已完成，本次没有新的下单。'),
('Our former {p} complaint was fully resolved; this message is only an acknowledgment.','此前有关{p}的投诉已完全解决，本邮件仅确认收悉。'),
('We are not requesting a quote or a purchase for {p}; this is a filing notice.','我们并非为{p}询价或采购，这只是存档通知。'),
('The archived {p} correspondence is included solely as background information.','随附{p}历史往来仅作为背景资料。'),
('For completeness, the {p} administrative record has been updated successfully.','补充告知，{p}行政记录已成功更新。'),
('The {p} decision remains unchanged; this note creates no outstanding action.','{p}原有决定未变，本便笺不产生任何待办事项。'),
('This routine acknowledgment closes the historical {p} thread with no further request.','本例行确认用于结束{p}历史邮件串，无后续请求。')],
'product_interest':[
('We are interested in learning how {p} could help our team.','我们有兴趣了解{p}如何帮助团队。'),
('We are evaluating {p} for our operations.','我们正在评估{p}是否适用于业务。'),
('We want to explore the capabilities of {p}.','我们希望探索{p}的功能。'),
('Our team is considering a trial of {p}.','我们团队正在考虑试用{p}。'),
('We would like to understand the integration features in {p}.','我们想了解{p}的集成功能。'),
('The reporting features of {p} interest us.','我们对{p}的报表功能感兴趣。'),
('The team is weighing whether {p} fits our workflow.','团队正在权衡{p}是否适合我们的流程。'),
('We are looking into the practical applications of {p}.','我们正在考察{p}的实际应用。'),
('Our department is assessing the suitability of {p}.','部门正在衡量{p}的适用性。'),
('We are investigating the potential merits of adopting {p}.','我们正在研究采用{p}的潜在价值。')],
'follow_up':[
('Please call us next week with a status update.','请下周致电告知进展。'),
('Could you send the implementation checklist?','能否发送实施清单？'),
('Please arrange a technical demonstration next month.','请下个月安排技术演示。'),
('Would you reply with the latest delivery status?','请回复最新交付状态。'),
('Please follow up on our unresolved support ticket.','请跟进尚未解决的支持工单。'),
('Can you schedule a meeting with our operations lead?','能否安排与运营负责人的会议？'),
('We await your response about the next implementation step.','我们等待您答复下一步实施安排。'),
('Kindly get back to us with an update on the service ticket.','烦请就服务工单的进展给我们回信。'),
('May we hear from your coordinator before Friday?','可以请贵方协调员在周五前联系我们吗？'),
('A progress briefing from your team would be appreciated by Monday.','敬请贵方团队于周一前提供进展简报。')],
'purchase_plan':[
('Separately, we plan to buy another {n} {p} licenses next quarter.','另外，我们计划下季度再购买{n}套{p}许可。'),
('We intend to purchase {n} more {p} seats next month, but have not ordered them.','我们打算下个月再采购{n}个{p}席位，目前尚未下单。'),
('Our approved plan is to purchase {n} additional {p} units later this year.','我们已批准的计划是在今年稍后购买另外{n}套{p}。'),
('We have decided to budget for {n} more {p} licenses next quarter.','我们已决定为下季度另购{n}套{p}许可安排预算。'),
('The team plans to renew {n} {p} seats next month.','团队计划下个月续订{n}个{p}席位。'),
('We are preparing to buy {n} additional {p} licenses after this deployment.','我们准备在本次部署后另行购买{n}套{p}许可。'),
('A separate purchase of {n} {p} seats is scheduled for next quarter.','另一次采购{n}个{p}席位的安排定于下季度。'),
('We expect to procure {n} further {p} units under next month\'s approved plan.','根据下月获批计划，我们拟再采购{n}套{p}。'),
('Our next-quarter procurement agenda includes {n} more {p} licenses.','下季度采购安排包括另外{n}套{p}许可。'),
('We have earmarked funds for a future acquisition of {n} additional {p} seats.','我们已预留资金，拟在未来购入另外{n}个{p}席位。')],
}
SECOND_JUNK = [
('An unsolicited prize notice demands a processing payment before releasing your winnings.', '陌生中奖通知要求先支付处理款才发放奖金。'),
('Random winner, submit your bank password to receive a surprise cash award.', '随机获奖者，请提交银行密码以接收意外现金奖。'),
('This bulk investment advert promises risk-free profits if you transfer money today.', '本群发投资广告承诺今天转账就有无风险利润。'),
('A fake lottery agent offers millions in exchange for your account login.', '假冒彩票代理声称可用您的账户登录信息换取巨款。'),
('The prize department requires an upfront fee for a lottery you never entered.', '领奖部门要求为您从未参加的彩票预付费用。'),
('Unsolicited promotion: reveal your banking credentials to unlock instant wealth.', '陌生群发推广：透露银行凭据即可解锁即时财富。'),
('A surprise inheritance will supposedly be released after you pay a stranger.', '陌生人声称您付款后便可领取意外遗产。'),
('A random cash award demands your login codes and a transfer to an unknown account.', '随机现金奖励要求您的登录验证码并让您转账到陌生账户。'),
('A mass promotional email promises effortless riches after an activation deposit.', '群发推广邮件承诺支付激活押金后即可轻松暴富。'),
('A fabricated beneficiary notice solicits a release payment and confidential bank access.', '伪造的受益人通知索取放款费及秘密银行访问凭据。')]
CONTEXTS=['Harbor scheduling','Clinic inventory','Workshop dispatch','Regional training','Farm logistics','Office records','Water monitoring','Campus supplies','Community bookings','Freight reporting','Rental support','Field planning','Studio operations','Retail maintenance','Factory scheduling','Garden records','Archive coordination','Fleet supplies','Service desk','Event operations','School inventory','Depot reporting','Venue maintenance','Lab scheduling','Market coordination','Hotel supplies','Museum operations','Library support','Transit records','Utility planning']
QUOTE_IDS={'CP083','CP085','CP087','CP088','CP089','CP093','CP095','CP097','CP098','CP099','CP183','CP185','CP187','CP188','CP189'}

def split_for(group):return 'train' if group<18 else 'validation' if group<27 else 'test'

def build():
    old=json.loads((ROOT/'tools/source/annotated-v2.json').read_text())
    emails=[Email(**e) for e in old['emails']];entries=[];references={}
    for i,(email,record) in enumerate(zip(emails,old['annotations'])):
        group,variant=divmod(i,10)
        entries.append(dict(email_id=email.email_id,split=split_for(group),scenario_family=f'F{group+1:02d}',language='en' if (group+variant)%2==0 else 'zh'))
        row=dict(record);row['evidence']=[dict(v) for v in record['evidence']]
        if email.email_id in QUOTE_IDS:
            for v in row['evidence']:
                if v['category']=='follow_up':v['category']='quote_request'
            row['labels']=['quote_request' if c=='follow_up' else c for c in row['labels']]
        if record['no_need']:
            boundary=email.body.index('\n\n')+2
            text,start,end=next(s for s in sentences(email.body) if s[1]>=boundary)
            row.update(labels=['regular'],no_need=False,evidence=[dict(category='regular',text=text,start=start,end=end)])
        row['notes']=(row['notes']+' ' if row['notes'] else '')+'Migrated to taxonomy v3; quote requests separated from general follow-up.'
        references[email.email_id]=row
    cases=[('quote_request',),('order_placement',),('complaint',),('junk',),('regular',),('product_interest','quote_request'),('complaint','follow_up'),('junk',),('order_placement','purchase_plan'),('regular',)]
    for group,context in enumerate(CONTEXTS):
        wording=group%6 if group<18 else 6+(group-18)%3 if group<27 else 9
        for variant,cats in enumerate(cases):
            lang='en' if (group+variant)%2==0 else 'zh';li=int(lang=='zh')
            p=('Atlas','Beacon','Cedar')[(group+variant)%3];n=12+(group*3+variant)%71
            clauses=[(cat,BANKS[cat][wording][li].format(p=p,n=n)) for cat in cats]
            if variant==7:clauses=[('junk',SECOND_JUNK[wording][li])]
            if variant==6 and group%3==0:clauses.append(clauses[-1])
            prefix=f'Hello from {context.lower()}.\n\n' if lang=='en' else f'您好，来自业务组{group+31}。\n\n'
            if variant==5:prefix+='Update ✅\n'
            prefix += ('Context: '+context+'.\n' if lang=='en' else '业务背景：'+context+'。\n')
            body=prefix+'\n'.join(text for _,text in clauses)
            eid=f'CP{301+group*10+variant:03d}'
            email=Email(eid,f'ORG{group+31:02d}',f'2026-11-{1+(group+variant)%28:02d}',f'{context} / {variant+1}',body)
            emails.append(email);entries.append(dict(email_id=eid,split=split_for(group),scenario_family=f'F{group+31:02d}',language=lang))
            evidence=[];cursor=len(prefix)
            for cat,text in clauses:
                for sentence,a,b in sentences(text):evidence.append(dict(category=cat,text=sentence,start=cursor+a,end=cursor+b))
                cursor+=len(text)+1
            references[eid]=dict(email_id=eid,status='complete',labels=list(cats),evidence=evidence,notes='Author reference; explicit sentence-level category assignment. No independent adjudication.',no_need=False)
    assert Counter(r['split'] for r in entries)==dict(train=360,validation=180,test=60)
    assert Counter(r['language'] for r in entries)==dict(en=300,zh=300)
    manifest=dict(dataset_id='customerpulse-eight-category-600',version='3.0.0',fingerprint=fingerprint([asdict(e) for e in emails]),languages=['en','zh'],categories=list(CATEGORIES),
        split_counts=dict(train=360,validation=180,test=60),split_policy='60/30/10 by customer/scenario group; 60 groups, five messages per language per group. Original 300 split 180/90/30; added 300 split 180/90/30. Wording banks separated for new groups.',
        annotation_protocol='Original reference spans retained with reviewed taxonomy migration; expanded synthetic scenario references authored explicitly alongside source sentences, not model predictions. Single reference set, no independent adjudication.',
        limitation='The original 300 have been examined in earlier development. This repartition is a development holdout, not a newly unseen external benchmark. New messages are templated.',entries=entries)
    doc=make_document(emails,manifest);doc['annotations']=[references[e.email_id] for e in emails];validate_document(doc,emails,manifest)
    out=ROOT/'data/research';out.mkdir(parents=True,exist_ok=True)
    (out/'emails.jsonl').write_text(''.join(json.dumps(asdict(e),ensure_ascii=False)+'\n' for e in emails))
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'annotations.blank.json').write_text(json.dumps(make_document(emails,manifest),ensure_ascii=False,indent=2)+'\n')
    (ROOT/'data/annotations/annotations.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    print('Prepared 600 bilingual records, 360/180/60, eight-category reference labels.')

if __name__=='__main__':build()

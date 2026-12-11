"""Authored training-only boundary contrasts; never copied into hold-out splits."""
# English / Chinese pairs share one scenario and remain in the training split.
# Each clause has its own evidence labels; multi-intent combinations are explicit.
CASES = [
('pricing_discussion','Could the rate in your offer come down a little?','贵方报盘中的价格能稍微下调吗？'),
('pricing_discussion','The quoted figure exceeds our ceiling; is there room for a discount?','报价超过我们的上限，是否还有折扣空间？'),
('pricing_discussion','Your earlier unit price is acceptable as a basis for negotiation.','贵方先前的单价可以作为谈判基础。'),
('pricing_discussion','Would you match the competing offer of 730 dollars per tonne?','能否匹配另一家每吨730美元的价格？'),
('pricing_discussion','Does the agreed price cover the export bags and freight?','议定价格是否包含出口包装袋和运费？'),
('pricing_discussion','Please lower the rate on your existing offer.','请下调现有报价中的单价。'),
('pricing_discussion','We can work with the number you sent; let us discuss payment terms.','您发来的价格我们可以接受，接下来讨论一下付款条款。'),
('pricing_discussion','Is the quoted discount still available for this batch?','此前报出的折扣对这一批仍适用吗？'),
('quote_request','Send us your first price offer for 32 tonnes of graphite powder.','请首次提供32吨石墨粉的价格。'),
('quote_request','Please calculate a delivered quotation for 70 tonnes.','请核算70吨材料的到货报价。'),
('quote_request','What is the price of the material in your catalogue?','贵方目录中这款材料的价格是多少？'),
('quote_request','Could you issue a fresh formal quotation for grade R72?','能否为R72牌号出具一份新的正式报价单？'),
('quote_request','We would like your current price list for recarburizers.','我们希望收到贵方增碳剂的现行价格表。'),
('sample_request','Can you mail a sample of 3kg for us to check it in the lab?','可否邮寄3kg样品，让我们在实验室检查一下？'),
('sample_request','Please courier 500g of the material for our first trial.','请快递500克材料供我们首次试验。'),
('sample_request','We need a little trial bag to see whether it works in our mix.','我们需要一小袋试样，看看能否用于我们的配料。'),
('sample_request','Could we have 1kg sent to the technical centre for testing?','能否寄1kg到技术中心做测试？'),
('sample_request','Please send a fresh trial portion of product B731.','请寄一份B731产品的新试样。'),
('sample_request','The original material was used up in successful tests; could you send another sample?','原材料已在顺利试验中耗尽，能否再寄一份样品？'),
('sample_request','We are glad to hear from you and hope to work together; please send 4 kilos for a suitability trial.','很高兴收到您的来信，希望有机会合作，请寄4公斤用于适用性试验。'),
('follow_up','Has the lab portion we asked for on Tuesday been shipped?','周二申请的试样是否已经寄出？'),
('follow_up','I am checking back about the technical question in our previous emails.','想再跟进一下前几封邮件中的技术问题。'),
('follow_up','Any movement on the material certificate promised earlier?','先前承诺的材料证书是否有进展？'),
('follow_up','Could you update us on the outstanding shipment?','能否更新一下尚未完成的发货进度？'),
('purchase_plan','We intend to procure 45 tonnes a month if qualification goes well.','若准入试验顺利，我们打算每月采购45吨。'),
('purchase_plan','The purchasing plan is for 18 tonnes next month, pending a satisfactory trial.','采购计划是下月18吨，仍待试验结果合格。'),
('purchase_plan','We will buy 22 tonnes after the laboratory confirms the specification.','实验室确认指标后，我们将采购22吨。'),
('purchase_plan','Our team plans a monthly purchase of 55 tons; the quoted figure of 820 dollars looks reasonable.','我们团队计划每月采购55吨，计划所用预算已获批准。'),
('purchase_plan','We are planning to buy 16 tons per month, subject to successful testing.','我们计划每月购买16吨，前提是测试通过。'),
('regular','A future project might use this material someday; we have made no decision.','未来某个项目也许会用到这种材料，目前没有任何决定。'),
('regular','The laboratory has finished testing the sample and no action remains.','实验室已经完成样品测试，当前没有待办事项。'),
('regular','The earlier quotation and sample are both received; thank you.','此前报价与样品均已收到，谢谢。'),
('regular','For information, the old purchase proposal was cancelled.','仅作通知，旧采购提案已取消。'),
('regular','Please ignore the scam text quoted below.','请忽略下方引用的诈骗内容。'),
('product_interest','Do you have this grade available for brake compounds?','是否有适用于刹车配方的这种牌号？'),
('product_interest','We found your site while looking for a source of carbon powder; can you supply it?','寻找碳粉货源时看到贵方网站，请问能否供应？'),
('product_interest','Our indicative consumption is 75 tonnes monthly; do you sell a grade for foundry use?','我们预计月耗75吨，请问是否销售铸造用牌号？'),
('product_interest','Which particle size would you suggest for drilling fluids?','对于钻井液应用，您建议哪种粒径？'),
('complaint','The replacement bag arrived contaminated and cannot be used.','补发的包装袋到货时受污染，无法使用。'),
('complaint','The latest shipment is short by four bags and this remains unresolved.','最新一批货少了四袋，目前仍未解决。'),
('order_placement','Please execute the signed order for 28 tonnes now.','请立即执行已签署的28吨订单。'),
('order_placement','This message places our firm order for grade M620 on the agreed terms.','本邮件按议定条款正式下单采购M620牌号。'),
('junk','Pay an activation fee to unlock guaranteed graphite investment riches overnight.','支付激活费，即可解锁石墨投资一夜暴富的保证收益。'),
('junk','You have won a huge prize; send your banking login to collect it.','您已获巨额奖金，请提供银行登录信息领取。'),
]
# Price acknowledgment itself is a pricing discussion, so keep the reference
# explicit when it occurs in a purchase-plan clause.
CASES[27]=('purchase_plan+pricing_discussion',CASES[27][1],'我们团队计划每月采购55吨，您之前报的每吨820美元看起来合理。')
MULTI = [
[("follow_up+pricing_discussion","Returning to our earlier price conversation, the offer for grade M118 looks workable.","继续此前的价格讨论，M118牌号报价看来可行。"),("purchase_plan","Our team intends to purchase 35 tonnes monthly after qualification.","团队打算通过准入后每月采购35吨。"),("sample_request","Could you courier a sample of 4kg so we can verify it in our application?","能否快递4kg样品，让我们验证其实际适用性？")],
[("pricing_discussion","Could you improve the unit rate in the last offer?","能否改善上一轮报价的单价？"),("quote_request","Please issue an updated formal quotation.","请出具更新后的正式报价。")],
[("purchase_plan","We plan a 65-tonne purchase if the production trial succeeds.","生产试验成功后，我们计划采购65吨。"),("sample_request","Send a trial bag of 1kg first, please.","请先寄1kg试样。")],
[("follow_up","Please update the report promised in our last call.","请更新上次通话承诺的报告。"),("sample_request","Separately, send a new sample of grade D45.","另外请寄一份D45牌号的新样品。")],
[("product_interest","Is this graphite suitable for high-temperature seals?","这种石墨是否适合高温密封？"),("sample_request","We also need a small bag for a trial.","我们还需要一小袋用于试验。")],
[("pricing_discussion","The previous rate is a useful starting point for us.","上一轮价格对我们来说是一个有用的讨论起点。"),("sample_request","Please send a 3 kg sample so we can see whether it fits our requirements.","请寄3公斤样品，让我们看看是否符合我们的要求。")],
]


def rows():
    return [[(labels,en,zh)] for labels,en,zh in CASES]+MULTI

"""Public household instructions; no object truth or changing scores."""
RULES={
 'wipe':'把杯、盘和勺暂放到前侧托盘，抓住折叠抹布，贴着桌面擦掉污渍，再把餐具放回原来的位置，杯柄和勺柄恢复原来的朝向；圆盘只要求正面朝上。污渍可能被餐具遮住。抹布需要接触桌面并移动，悬空划过或静止按住不会清洁。餐具不能掉出桌面。终局释放餐具和抹布并撤手，按清洁面积与完成暂存、复原的餐具比例共同计分。',
 'grocery':'撑开无提手牛皮纸餐袋，使两侧内褶展开，从袋口装入牛奶盒、罐头、面食盒、苹果和鸡蛋盒。袋内空间有限，需规划朝向和堆放层次。合理安排空间和先后顺序，避免压坏或摔坏鸡蛋盒。最后捏住袋口上沿的纸边，把袋底提离桌面至少7厘米，保持直立稳定至少1秒；终局继续捏着纸边。同时接触袋口的夹爪，其指侧可碰货物上方的上层纸面；不得托住袋内货物或袋底。按提起后完整留在袋内的完好货物数计分，最多5件。纸袋的折痕能保留一部分撑开后的形状，向内挤压可使袋口重新合拢。',
 'sweep':'一手抓小刷柄，一手抓簸箕柄，把桌上的12块碎屑扫进簸箕，再倒进右侧垃圾桶。簸箕唇边需要贴近桌面，握住刷子后用刷毛推动碎屑，可隔着一颗或多颗碎屑推动另一颗。刷毛施力后，后续接触和向簸箕的连续运动须能对应。机械臂和夹爪不得直接接触碎屑或垃圾桶，碎屑必须由刷子和簸箕处理。允许反复收集遗漏，扫到桌下不算成功。按经手持簸箕收集、最终稳定留在垃圾桶中的碎屑数计分。'}


def public_task(task,budget):
    from robotower.protocol import Episode
    Episode(budget)
    return {'protocol':'steadyplay-household-development-v1','task':task,'rules':RULES[task],
        'budget':budget,'rule_status':'development; physical thresholds require native calibration',
        'interactions':'move、gripper、act、wait、observe、submit及无效请求各计一次；初始与动作附带观测免费。',
        'termination':'可提前提交或耗尽预算；终局保持当前控制目标继续观察3秒，不再执行新动作。',
        'physics':('每个公开控制步为0.004秒，内部使用4个0.001秒接触求解子步；请求之间暂停。实时推理延迟协议另行定义。'
                   if task=='grocery' else '0.004秒物理步长；请求之间暂停。实时推理延迟协议另行定义。'),
        'observations':'三路RGB、机器人本体反馈与公开标定。不提供物体真值、接触、污渍覆盖数、损伤数值或运行中分数。可从图像观察污渍减少与鸡蛋盒损坏。'}

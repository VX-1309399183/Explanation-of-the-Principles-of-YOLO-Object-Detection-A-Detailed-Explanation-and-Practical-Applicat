
Yolov8的详解与实战-


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/9dd7a3d716f84ef0bad93da688d2b32c.png)

文章目录
摘要
模型详解
C2F模块
Loss
head部分
模型实战
训练COCO数据集
下载数据集
COCO转yolo格式数据集（适用V4，V5，V6，V7，V8）
配置yolov8环境
训练
测试
训练自定义数据集
Labelme数据集

## 摘要

YOLOv8 是 ultralytics 公司在 2023 年 1月 10 号开源的 YOLOv5 的下一个重大更新版本，目前支持图像分类、物体检测和实例分割任务，鉴于Yolov5的良好表现，Yolov8在还没有开源时就收到了用户的广泛关注。yolov8的整体架构如下：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/32868a7232624e2f95e29ca04d9ef0e9.png)

## Yolov8的改进之处有以下几个地方：

Backbone：使用的依旧是CSP的思想，将YOLOv5中的C3模块被替换成了C2f模块，实现了进一步的轻量化，同时YOLOv8依旧使用了YOLOv5等架构中使用的SPPF模块；
PAN-FPN：YOLOv8依旧使用了PAN的思想，不同的是YOLOv8将YOLOv5中PAN-FPN上采样阶段中的卷积结构删除了，同时也将C3模块替换为了C2f模块；
Decoupled-Head：这一点源自YOLOX；分类和回归两个任务的head不再共享参数，YoloV8也借鉴了这样的head设计。
Anchor-Free：YOLOv8抛弃了以往的Anchor-Base，使用了Anchor-Free的思想；
损失函数：YOLOv8使用VFL Loss作为分类损失，使用DFL Loss+CIOU Loss作为分类损失；
样本匹配：YOLOv8抛弃了以往的IOU匹配或者单边比例的分配方式，而是使用了Task-Aligned Assigner匹配方式。
yolov8是个模型簇，从小到大包括：yolov8n、yolov8s、yolov8m、yolov8l、yolov8x等。模型参数、运行速度、参数量等详见下表：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/bb28d1eb8780411098ec10ad3e96fb83.png)


## 对比yolov5

，如下表：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/5c2ded78995c4208ac4df04e98b9fe7f.png)


mAP和参数量都上升了不少，具体的感受还是要亲自实践一番。
这篇文章首先对YoloV8做详细的讲解，然后实现对COCO数据集的训练和测试，最后，实现自定义数据集的训练和测试。

希望能帮助到朋友们！

分割的结果


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/d929610a562d49f2a0a08dc0c39c33a2.png)


## 分类的结果


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/f9643211e4d0492f9957ebaa50dc4b5d.png)


## 模型详解

C2F模块
yolov8将yolov5中的C3模块换成了C2F模型，我们先了解一下C3模块，如图：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/629e424517cf447584db66afab8bb72b.png)


C3模块，其主要是借助CSPNet提取分流的思想，同时结合残差结构的思想，设计了所谓的C3 Block，这里的CSP主分支梯度模块为BottleNeck模块，堆叠的个数由参数n来进行控制，不同的模型，n的个数也不相同。C3的pytorch代码如下：
class C3(nn.Module):# CSP Bottleneck with 3 convolutionsdef __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansionsuper().__init__()c_ = int(c2 * e)  # hidden channelsself.cv1 = Conv(c1, c_, 1, 1)self.cv2 = Conv(c1, c_, 1, 1)self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))def forward(self, x):return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
接下来，我们一起学习C2F模块，先经过一个Conv，然后使用chunk函数将out平均拆分成两个向量，然后保存到list中，将后半部分输入到Bottleneck Block里面，Bottleneck Block里面有n个Bottleneck，将每个Bottleneck的输出都追加list中，有n个，所以拼接之后的out等于0.5✖(n+2)。然后经过一个Conv输出，所以输出为h×w×c_out。如下图：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/02ebaa9c61b943cea6b65798681e2225.png)



如果还是比较难懂，我将具体的数据代入图中，得出下图：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/87765254f5664996835f243759aa2e2f.png)


## Loss

对于YOLOv8，其分类损失为VFL Loss，其回归损失为CIOU Loss+DFL的形式，这里Reg_max默认为16。
VFL主要改进是提出了非对称的加权操作，FL和QFL都是对称的。而非对称加权的思想来源于论文PISA，该论文指出首先正负样本有不平衡问题，即使在正样本中也存在不等权问题，因为mAP的计算是主正样本。


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/7c79ba234fc448f49607a076e387d174.png)


q是label，正样本时候q为bbox和gt的IoU，负样本时候q=0，当为正样本时候其实没有采用FL，而是普通的BCE，只不过多了一个自适应IoU加权，用于突出主样本。而为负样本时候就是标准的FL了。可以明显发现VFL比QFL更加简单，主要特点是正负样本非对称加权、突出正样本为主样本。
针对这里的DFL（Distribution Focal Loss），其主要是将框的位置建模成一个 general distribution，让网络快速的聚焦于和目标位置距离近的位置的分布。


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/da503edd7c7b41e287fafc35ea90561a.png)


DFL 能够让网络更快地聚焦于目标 y 附近的值，增大它们的概率；
DFL的含义是以交叉熵的形式去优化与标签y最接近的一左一右2个位置的概率，从而让网络更快的聚焦到目标位置的邻近区域的分布；也就是说学出来的分布理论上是在真实浮点坐标的附近，并且以线性插值的模式得到距离左右整数坐标的权重。
head部分
相对于YOLOv5，YOLOv8将Head里面C3模块替换为了C2f，将上采样之前的1×1卷积去除了，将Backbone不同阶段输出的特征直接送入了上采样操作。通过下图对比可以看出差别：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/37b202201e3d4d04b960020d0ba2eabc.png)




![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/89ade243fa8f49f893708adc6d4ab1de.png)


YOLOv8则是使用了Decoupled-Head，同时由于使用了DFL 的思想，因此回归头的通道数也变成了4*reg_max的形式：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/c2b0e73ac43842a1acba5b82ff2962f5.png)

## 模型实战

训练COCO数据集
本次使用2017版本的COCO数据集作为例子，演示如何使用YoloV8训练和预测。
下载数据集
Images:
2017 Train images [118K/18GB] ：http://images.cocodataset.org/zips/train2017.zip
2017 Val images [5K/1GB]：http://images.cocodataset.org/zips/val2017.zip
2017 Test images [41K/6GB]：http://images.cocodataset.org/zips/unlabeled2017.zip
Annotations:
2017 annotations_trainval2017 [241MB]：http://images.cocodataset.org/annotations/annotations_trainval2017.zip
COCO转yolo格式数据集（适用V4，V5，V6，V7，V8）
最初的研究论文中，COCO中有91个对象类别。然而，在2014年的第一次发布中，仅发布了4, 65, 66, 67, 68, 69, 70, 71, 72,None, 73, 74, 75, 76, 77, 78, 79, None]return x


接下来，开始格式转换，工程的目录如下：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/1e5a102a73e94b85ba82df03e3ef1495.png)

开始运行：


![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/349144d730c1479aa00ed1e03dc1c85b.png)




![添加图片注释，不超过 140 字（可选）](https://i-blog.csdnimg.cn/direct/982265b412ec4ba690db20e25833af0a.png)

## 配置yolov8环境

可以直接安装requirements.txt里面所有的库文件，执行安装命令：
pip install -r requirements.txt
如果不想安装这么多库文件，在运行的时候，查看缺少哪个库，就安装哪个库，比如我的环境：
pip install thop
我的本地只缺少了这个库文件。



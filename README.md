如何使用深度学习框架目标检测算法yolov8训练占道经营摆摊识别数据集  识别检测违法占道经营摆摊检测 建立基于深度学习的占道摆摊行为检测
@[toc]

违法占道经营识别检测数据集 ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/66f2c620b5d1459388c4c6ac62ec21c4.png)

yolo格式 TXT
类别：占道经营一种
数据已划分
训练集：4726
验证集：500
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/13a4bd09756740068d62f3bb86444734.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/99f455864663406f944782b818bc7886.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/383df99f133d427f804457d10b10b60a.png)
如何使用YOLOv8训练占道经营识别数据集，并完成模型训练、评估、推理和可视化。

---

### **1. 环境准备**
确保安装了必要的库：
```bash
# 安装YOLOv8的ultralytics库
pip install ultralytics

# 其他依赖库
pip install opencv-python matplotlib
```

---

### **2. 数据集格式与目录结构**

#### **YOLO格式说明**
每张图像对应一个txt文件，标注内容格式如下：
```
<class_id> <x_center> <y_center> <width> <height>
```
- `class_id`：类别索引（从0开始）。
- `x_center`, `y_center`：边界框中心点的归一化坐标（范围[0, 1]）。
- `width`, `height`：边界框宽度和高度的归一化值（范围[0, 1]）。

#### **目录结构**
将数据集组织成以下结构：
```
dataset/
├── images/
│   ├── train/  # 训练集图像
│   ├── val/    # 验证集图像
└── labels/
    ├── train/  # 训练集标签
    ├── val/    # 验证集标签
```

---

### **3. 创建数据配置文件**
创建一个YAML文件（例如`dataset.yaml`），用于描述数据集的路径和类别信息：
```yaml
train: dataset/images/train  # 训练集图像路径
val: dataset/images/val      # 验证集图像路径

nc: 1  # 类别数量（占道经营一种）
names: ['illegal_occupation']  # 类别名称
```

---

### **4. 加载预训练模型并训练**

#### **训练代码**
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 使用YOLOv8 Nano模型

# 配置数据集
data_yaml = 'dataset.yaml'

# 开始训练
results = model.train(
    data=data_yaml,
    epochs=50,       # 训练轮数
    imgsz=640,       # 输入图像尺寸
    batch=16,        # 批量大小
    device='cuda'    # 使用GPU
)

# 验证模型
metrics = model.val()
print(metrics)
```

---

### **5. 评估模型**

在验证集上评估模型性能：
```python
# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 验证模型
metrics = model.val(data=data_yaml)
print(f"mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")
```

---

### **6. 加载训练好的模型进行推理**

#### **读取图像并显示结果**
```python
import cv2
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 读取测试图像
image_path = 'test_image.jpg'
image = cv2.imread(image_path)

# 推理
results = model(image)

# 显示结果
for result in results:
    boxes = result.boxes.xyxy.cpu().numpy()  # 边界框坐标
    scores = result.boxes.conf.cpu().numpy()  # 置信度
    class_ids = result.boxes.cls.cpu().numpy()  # 类别ID

    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = f"{result.names[int(cls_id)]} {score:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# 显示图像
cv2.imshow("Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

### **7. 可视化模型性能**

#### **绘制预测结果**
可以使用Matplotlib绘制预测结果：
```python
import matplotlib.pyplot as plt
from PIL import Image

# 将OpenCV图像转换为PIL格式
pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

# 显示图像
plt.figure(figsize=(10, 10))
plt.imshow(pil_image)
plt.axis('off')
plt.show()
```

---

### **8. 总结**

以上代码展示了如何使用YOLOv8训练占道经营识别数据集，并完成模型训练、评估、推理和可视化。以下是主要步骤总结：
1. **数据准备**：整理数据集为YOLO格式，并创建数据配置文件。
2. **模型训练**：加载预训练权重，开始训练并保存最佳模型。
3. **模型评估**：在验证集上评估模型性能。
4. **推理与可视化**：加载训练好的模型进行推理，并显示检测结果。

您可以根据实际需求调整超参数（如`epochs`、`imgsz`等）以优化模型性能。仅供参考。

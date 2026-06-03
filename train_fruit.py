# -*- coding: utf-8 -*-
"""
水果分类模型训练脚本
- 二分模型：苹果 vs 香蕉
- 四分模型：苹果 vs 香蕉 vs 葡萄 vs 菠萝
"""

import os
import shutil
import random
from pathlib import Path
from ultralytics import YOLO


def prepare_dataset(source_dir, target_dir, classes, train_ratio=0.8):
    """
    准备数据集，分割训练集和验证集

    Args:
        source_dir: 源数据目录
        target_dir: 目标数据目录
        classes: 要包含的类别列表
        train_ratio: 训练集比例
    """
    source_path = Path(source_dir)
    target_path = Path(target_dir)

    # 创建目录结构
    for split in ['train', 'val']:
        for cls in classes:
            (target_path / split / cls).mkdir(parents=True, exist_ok=True)

    # 对每个类别进行分割
    for cls in classes:
        cls_dir = source_path / cls
        if not cls_dir.exists():
            print(f"警告: 类别目录不存在 {cls_dir}")
            continue

        # 获取所有图片文件
        images = list(cls_dir.glob('*.png')) + list(cls_dir.glob('*.jpg'))
        random.shuffle(images)

        # 分割训练集和验证集
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # 复制文件
        for img in train_images:
            shutil.copy2(img, target_path / 'train' / cls / img.name)
        for img in val_images:
            shutil.copy2(img, target_path / 'val' / cls / img.name)

        print(f"{cls}: 训练集 {len(train_images)} 张, 验证集 {len(val_images)} 张")


def train_model(model_name, data_dir, epochs=50, img_size=224, batch_size=16, model_name_suffix=''):
    """
    训练YOLO分类模型

    Args:
        model_name: 预训练模型路径
        data_dir: 数据集目录路径
        epochs: 训练轮数
        img_size: 图片尺寸
        batch_size: 批次大小
        model_name_suffix: 模型名称后缀
    """
    print(f"\n{'='*60}")
    print(f"开始训练: {model_name}")
    print(f"数据集: {data_dir}")
    print(f"{'='*60}\n")

    # 加载预训练模型
    model = YOLO(model_name)

    # 训练模型
    results = model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=10,  # 早停耐心值
        save=True,
        save_period=10,  # 每10轮保存一次
        device='0',  # 使用GPU训练
        workers=4,
        project='runs/classify',
        name=f'fruit_{model_name_suffix}',
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        verbose=True,
    )

    print(f"\n训练完成! 结果保存在: {results.save_dir}")
    return results


def main():
    # 设置随机种子以确保可重复性
    random.seed(42)

    # 源数据目录
    source_dir = 'Fruitdata'

    # ============ 二分模型（苹果 vs 香蕉）============
    print("\n" + "="*60)
    print("准备二分数据集（苹果 vs 香蕉）")
    print("="*60)

    binary_classes = ['Apples', 'Bananas']
    binary_dir = 'Fruitdata_binary'

    # 准备数据集
    prepare_dataset(source_dir, binary_dir, binary_classes)

    # 训练二分模型
    binary_results = train_model(
        model_name='yolov8n-cls.pt',
        data_dir=binary_dir,
        epochs=50,
        img_size=224,
        batch_size=16,
        model_name_suffix='binary'
    )

    # ============ 四分模型（苹果 vs 香蕉 vs 葡萄 vs 菠萝）============
    print("\n" + "="*60)
    print("准备四分数据集（苹果 vs 香蕉 vs 葡萄 vs 菠萝）")
    print("="*60)

    quad_classes = ['Apples', 'Bananas', 'Grapes', 'Pineapples']
    quad_dir = 'Fruitdata_quad'

    # 准备数据集
    prepare_dataset(source_dir, quad_dir, quad_classes)

    # 训练四分模型
    quad_results = train_model(
        model_name='yolov8n-cls.pt',
        data_dir=quad_dir,
        epochs=50,
        img_size=224,
        batch_size=16,
        model_name_suffix='quad'
    )

    print("\n" + "="*60)
    print("所有训练完成!")
    print("="*60)
    print(f"\n二分模型保存在: {binary_results.save_dir}")
    print(f"四分模型保存在: {quad_results.save_dir}")
    print("\n使用以下命令进行预测:")
    print(f"  二分模型: yolo classify predict model={binary_results.save_dir}/weights/best.pt source='测试图片路径'")
    print(f"  四分模型: yolo classify predict model={quad_results.save_dir}/weights/best.pt source='测试图片路径'")


if __name__ == '__main__':
    main()

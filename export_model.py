from ultralytics import YOLO
from pathlib import Path

def export_model(model_path, export_format='onnx', **kwargs):
    """
    导出YOLOv8模型到指定格式
    
    Args:
        model_path: 模型权重路径
        export_format: 导出格式 ('onnx', 'openvino', 'engine', 'coreml', 'tflite', 等)
        **kwargs: 其他导出参数
    
    支持的格式:
        - onnx: ONNX格式
        - openvino: OpenVINO IR格式
        - engine: TensorRT
        - coreml: CoreML (macOS)
        - saved_model: TensorFlow SavedModel
        - pb: TensorFlow GraphDef
        - tflite: TensorFlow Lite
        - edgetpu: TensorFlow Edge TPU
        - tfjs: TensorFlow.js
    """
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    print(f"导出格式: {export_format}")
    print("开始导出...")
    
    # 导出模型
    export_path = model.export(format=export_format, **kwargs)
    
    print(f"\n导出成功!")
    print(f"导出路径: {export_path}")
    
    return export_path


def export_onnx_with_options(model_path, 
                              dynamic=False, 
                              simplify=True,
                              opset=11,
                              half=False):
    """
    导出ONNX模型并指定详细参数
    
    Args:
        model_path: 模型权重路径
        dynamic: 是否使用动态输入尺寸
        simplify: 是否简化ONNX模型
        opset: ONNX opset版本
        half: 是否使用FP16半精度
    """
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    print(f"ONNX导出参数:")
    print(f"  动态输入: {dynamic}")
    print(f"  简化模型: {simplify}")
    print(f"  Opset版本: {opset}")
    print(f"  半精度: {half}")
    print("\n开始导出...")
    
    # 导出为ONNX
    export_path = model.export(
        format='onnx',
        dynamic=dynamic,
        simplify=simplify,
        opset=opset,
        half=half
    )
    
    print(f"\n导出成功!")
    print(f"导出路径: {export_path}")
    
    # 显示文件大小
    export_file = Path(export_path)
    if export_file.exists():
        size_mb = export_file.stat().st_size / (1024 * 1024)
        print(f"文件大小: {size_mb:.2f} MB")
    
    return export_path


def export_multiple_formats(model_path, formats=['onnx', 'openvino']):
    """
    导出模型到多种格式
    
    Args:
        model_path: 模型权重路径
        formats: 要导出的格式列表
    """
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    exported_paths = {}
    
    for fmt in formats:
        print(f"\n{'='*60}")
        print(f"导出格式: {fmt}")
        print('='*60)
        try:
            export_path = model.export(format=fmt)
            exported_paths[fmt] = export_path
            print(f"✓ {fmt} 导出成功: {export_path}")
        except Exception as e:
            print(f"✗ {fmt} 导出失败: {e}")
    
    print(f"\n{'='*60}")
    print("导出汇总:")
    print('='*60)
    for fmt, path in exported_paths.items():
        print(f"  {fmt}: {path}")
    
    return exported_paths


if __name__ == '__main__':
    # 设置模型路径
    model_path = 'runs/segment/train23/weights/best.pt'
    
    print("="*60)
    print("YOLOv8模型导出脚本")
    print("="*60)
    
    # ===== 示例1: 导出为ONNX (基本) =====
    print("\n[示例1] 导出为ONNX格式 (基本)")
    print("-"*60)
    export_model(model_path, export_format='onnx')
    
    # ===== 示例2: 导出为ONNX (自定义参数) =====
    # print("\n[示例2] 导出为ONNX格式 (自定义参数)")
    # print("-"*60)
    # export_onnx_with_options(
    #     model_path=model_path,
    #     dynamic=True,      # 动态输入尺寸
    #     simplify=True,     # 简化模型
    #     opset=11,          # ONNX opset版本
    #     half=False         # 使用FP32精度
    # )
    
    # ===== 示例3: 导出为OpenVINO =====
    # print("\n[示例3] 导出为OpenVINO格式")
    # print("-"*60)
    # export_model(model_path, export_format='openvino')
    
    # ===== 示例4: 导出为TensorRT =====
    # print("\n[示例4] 导出为TensorRT格式")
    # print("-"*60)
    # export_model(
    #     model_path, 
    #     export_format='engine',
    #     half=True,          # 使用FP16
    #     workspace=4         # GPU工作空间大小(GB)
    # )
    
    # ===== 示例5: 批量导出多种格式 =====
    # print("\n[示例5] 批量导出多种格式")
    # print("-"*60)
    # export_multiple_formats(
    #     model_path=model_path,
    #     formats=['onnx', 'openvino', 'tflite']
    # )
    
    # print("\n" + "="*60)
    # print("导出完成!")
    # print("="*60)
    
    # print("\n使用导出的模型进行推理:")
    # print("  ONNX:")
    # print("    from ultralytics import YOLO")
    # print("    model = YOLO('best.onnx')")
    # print("    results = model.predict('image.jpg')")
    # print("\n  OpenVINO:")
    # print("    model = YOLO('best_openvino_model/')")
    # print("    results = model.predict('image.jpg')")
    # print("\n  命令行:")
    # print("    yolo segment predict model=best.onnx source=image.jpg")

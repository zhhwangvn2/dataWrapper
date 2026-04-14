from ultralytics import YOLO
from pathlib import Path
import cv2

def inference_single_image(model_path, image_path, conf_threshold=0.25, save_dir='inference_results'):
    """
    使用训练好的模型对单张图片进行推理
    
    Args:
        model_path: 模型权重路径
        image_path: 图片路径
        conf_threshold: 置信度阈值
        save_dir: 结果保存目录
    """
    # 加载模型
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 推理
    print(f"推理图片: {image_path}")
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True,
        save_txt=True,
        save_conf=True,
        project=save_dir,
        name='predict',
        exist_ok=True
    )
    
    # 打印结果
    for result in results:
        boxes = result.boxes
        masks = result.masks
        
        print(f"\n检测到 {len(boxes)} 个目标:")
        for i, box in enumerate(boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls]
            print(f"  目标 {i+1}: {class_name} (置信度: {conf:.3f})")
        
        if masks is not None:
            print(f"生成了 {len(masks)} 个分割掩码")
    
    print(f"\n结果已保存到: {save_dir}/predict")
    return results


def inference_batch(model_path, image_dir, conf_threshold=0.25, save_dir='inference_results'):
    """
    批量推理文件夹中的所有图片
    
    Args:
        model_path: 模型权重路径
        image_dir: 图片文件夹路径
        conf_threshold: 置信度阈值
        save_dir: 结果保存目录
    """
    # 加载模型
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 批量推理
    print(f"批量推理文件夹: {image_dir}")
    results = model.predict(
        source=image_dir,
        conf=conf_threshold,
        save=True,
        save_txt=True,
        save_conf=True,
        project=save_dir,
        name='batch_predict',
        exist_ok=True
    )
    
    print(f"\n共处理 {len(results)} 张图片")
    print(f"结果已保存到: {save_dir}/batch_predict")
    return results


def inference_video(model_path, video_path, conf_threshold=0.25, save_dir='inference_results'):
    """
    对视频进行推理
    
    Args:
        model_path: 模型权重路径
        video_path: 视频文件路径
        conf_threshold: 置信度阈值
        save_dir: 结果保存目录
    """
    # 加载模型
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 视频推理
    print(f"推理视频: {video_path}")
    results = model.predict(
        source=video_path,
        conf=conf_threshold,
        save=True,
        project=save_dir,
        name='video_predict',
        exist_ok=True
    )
    
    print(f"\n视频处理完成")
    print(f"结果已保存到: {save_dir}/video_predict")
    return results


def inference_camera(model_path, conf_threshold=0.25, camera_id=0):
    """
    使用摄像头实时推理
    
    Args:
        model_path: 模型权重路径
        conf_threshold: 置信度阈值
        camera_id: 摄像头ID (默认0)
    """
    # 加载模型
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 实时推理
    print(f"启动摄像头 {camera_id}")
    print("按 'q' 键退出")
    results = model.predict(
        source=camera_id,
        conf=conf_threshold,
        show=True,
        stream=True
    )
    
    # 处理流式结果
    for result in results:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


if __name__ == '__main__':
    # 设置模型路径 (使用最佳权重)
    model_path = 'runs/segment/train23/weights/best.pt'
    
    # 示例1: 单张图片推理
    print("=" * 60)
    print("示例1: 单张图片推理")
    print("=" * 60)
   
    inference_single_image(
        model_path=model_path,
        # image_path='final_merged_dataset_1222/images/val/0_6.jpg',
        image_path='/home/visionnav/Downloads/chuan/22.jpg',
        conf_threshold=0.25
    )


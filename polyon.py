from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np


def simplify_polygon_dp(contour: np.ndarray,
                        epsilon_ratio: float = 0.02,
                        target_vertices: int = None,
                        min_vertices: int = 3) -> np.ndarray:
    """使用 Douglas-Peucker 算法精简多边形顶点。

    Args:
        contour: 输入轮廓, 形状 (N, 1, 2) 或 (N, 2)
        epsilon_ratio: 精简程度系数, 相对于轮廓周长的比例。
                       值越大精简越多, 一般取 0.01~0.05
        target_vertices: 目标顶点数(可选)。若指定, 会自动调整 epsilon 以接近该顶点数
        min_vertices: 最少保留顶点数, 默认3(三角形)

    Returns:
        精简后的多边形顶点, 形状 (M, 2), M <= N
    """
    # 统一形状为 (N, 1, 2)
    if contour.ndim == 2:
        contour = contour.reshape(-1, 1, 2)

    peri = cv2.arcLength(contour, True)

    if target_vertices is not None:
        # 自动搜索合适的 epsilon 以得到目标顶点数
        best_approx = contour.reshape(-1, 2)
        for ratio in np.linspace(0.001, 0.15, 50):
            eps = ratio * peri
            approx = cv2.approxPolyDP(contour, eps, True)
            if len(approx) <= target_vertices:
                best_approx = approx.reshape(-1, 2)
                break
            if len(approx) >= min_vertices:
                best_approx = approx.reshape(-1, 2)
        return best_approx
    else:
        # 使用固定比例精简
        epsilon = epsilon_ratio * peri
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < min_vertices:
            # 若精简过度, 减小 epsilon 重试
            epsilon = 0.005 * peri
            approx = cv2.approxPolyDP(contour, epsilon, True)
        return approx.reshape(-1, 2)


def extract_simplified_contours_from_mask(mask: np.ndarray,
                                          min_area: float = 100.0,
                                          epsilon_ratio: float = 0.02) -> list[np.ndarray]:
    """从mask中提取并精简轮廓(使用Douglas-Peucker算法)。

    Args:
        mask: 原始mask图像, 形状(H, W)或(H, W, 1), 值为0/255或0/1
        min_area: 忽略过小噪声区域的最小面积
        epsilon_ratio: Douglas-Peucker 精简系数(相对于周长), 值越大精简越多

    Returns:
        simplified_contours: 精简后的轮廓列表, 每个元素形状 (N_i, 2)
    """
    # 保证为单通道uint8 0/255
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.uint8) * 255

    # 查找所有外轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return []

    simplified_contours = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        # 应用 Douglas-Peucker 精简
        simplified = simplify_polygon_dp(cnt, epsilon_ratio=epsilon_ratio)
        simplified_contours.append(simplified)

    return simplified_contours


if __name__ == '__main__':
    # 设置模型路径
    model_path = 'runs/segment/train4/weights/best.pt'
    image_path = '/home/visionnav/Documents/zhhwang/data_wrap/test/test3.jpg'
    
    print("=" * 60)
    print("Douglas-Peucker 轮廓精简")
    print("=" * 60)
    
    # 加载模型并推理
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    print(f"推理图片: {image_path}")
    results = model.predict(source=image_path, conf=0.6, verbose=False)

    # 输出目录
    out_dir = Path('polygon_results')
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_idx, result in enumerate(results):
        if result.masks is None:
            print("未检测到实例")
            continue

        # 原图(BGR)
        orig_img = result.orig_img.copy()
        oh, ow = orig_img.shape[:2]

        # YOLOv8 分割 mask: [num_instances, H, W]
        masks_data = result.masks.data.cpu().numpy()

        print(f"\n检测到 {len(masks_data)} 个实例")

        for inst_idx, m in enumerate(masks_data):
            # 提取精简后的轮廓
            simplified_contours = extract_simplified_contours_from_mask(m, epsilon_ratio=0.01)
            
            if len(simplified_contours) == 0:
                continue

            # 计算缩放比例: mask坐标 -> 原图坐标
            mh, mw = m.shape[:2]
            sx, sy = ow / mw, oh / mh

            def scale_poly(poly: np.ndarray) -> np.ndarray:
                poly = poly.astype(float)
                poly[:, 0] *= sx
                poly[:, 1] *= sy
                return poly.astype(int)

            # 在原图上绘制精简后的轮廓
            for cnt_idx, simp_cnt in enumerate(simplified_contours):
                simp_cnt_img = scale_poly(simp_cnt)
                
                # 绘制轮廓(绿色)
                cv2.polylines(orig_img, [simp_cnt_img], isClosed=True, color=(0, 255, 0), thickness=2)
                
                # 绘制顶点(红色圆点)
                for pt in simp_cnt_img:
                    cv2.circle(orig_img, tuple(pt), 5, (0, 0, 255), -1)

                # 打印精简后的顶点信息
                print(f"  实例 {inst_idx} 轮廓 {cnt_idx}: 顶点数 {len(simp_cnt)}")

        # 保存精简轮廓结果
        output_path = out_dir / f"img{img_idx}_simplified.jpg"
        cv2.imwrite(str(output_path), orig_img)
        print(f"\n精简轮廓结果已保存到: {output_path}")

        # 保存原始掩模叠加原图的结果
        overlay_img = result.orig_img.copy()
        
        # 为每个实例生成不同颜色的半透明掩模
        colors = [
            (0, 255, 0),    # 绿色
            (255, 0, 0),    # 蓝色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 紫色
            (0, 255, 255),  # 黄色
        ]
        
        for inst_idx, m in enumerate(masks_data):
            # 将mask缩放到原图尺寸
            mask_resized = cv2.resize(m.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
            mask_binary = (mask_resized > 0.5).astype(np.uint8)
            
            # 选择颜色
            color = colors[inst_idx % len(colors)]
            
            # 创建彩色掩模
            colored_mask = np.zeros_like(overlay_img)
            colored_mask[mask_binary == 1] = color
            
            # 半透明叠加
            alpha = 0.4
            overlay_img = cv2.addWeighted(overlay_img, 1, colored_mask, alpha, 0)
            
            # 绘制掩模轮廓边缘
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_img, contours, -1, color, 2)

        # 保存掩模叠加图
        mask_overlay_path = out_dir / f"img{img_idx}_mask_overlay.jpg"
        cv2.imwrite(str(mask_overlay_path), overlay_img)
        print(f"原始掩模叠加结果已保存到: {mask_overlay_path}")

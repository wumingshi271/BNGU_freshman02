import cv2
import numpy as np

if __name__ == '__main__':
    # 读取图像，并且检查图像是否已经读取
    img = cv2.imread('image.png')
    if img is None:
        raise ValueError("无法读取图像，请检查图像路径")

    # 获取hsv的取值
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_h, img_s, img_v = cv2.split(img_hsv)
    # 阈值化处理，提取高亮度
    mask_h = cv2.inRange(img_h, 0, 255)
    mask_s = cv2.inRange(img_s, 0, 255)
    mask_v = cv2.inRange(img_v, 245, 255)
    # 对hsv的mask取与操作
    mask_h_and_s = cv2.bitwise_and(mask_h, mask_s)
    mask = cv2.bitwise_and(mask_h_and_s, mask_v)
    # 在mask的位置对两个图像取与，获得特定的图像
    img_out = cv2.bitwise_and(img, img, mask=mask)

    # 获取灰度图像
    gray = cv2.cvtColor(img_out, cv2.COLOR_BGR2GRAY)

    #去除小噪点，使轮廓更加完整
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.erode(gray, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=1)


    # 查找所有轮廓
    countours , _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 遍历轮廓，查找六边形
    for cnt in countours:
        # 过滤掉面积小的轮廓
        area = cv2.contourArea(cnt)
        if area < 700:
            continue
        # 计算轮廓周长，用于多边形拟合的精度控制
        perimeter = cv2.arcLength(cnt, True)
        # epsilon: 拟合精度（六边形轮廓比较规则，精度应当适当调大）
        epsilon = 0.04 * perimeter
        # 多边形拟合
        approx_polygon = cv2.approxPolyDP(cnt, epsilon, True)
        # 提取顶点的数量
        vertices = approx_polygon.reshape(-1, 2)
        vertices_count = len(vertices)
        # 筛选六边形（顶点数量为6）
        if vertices_count == 6:
            # 计算并绘制矩形
            x, y, w, h = cv2.boundingRect(approx_polygon)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow('img', img)
    cv2.imwrite('result.jpg', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
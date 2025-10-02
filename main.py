import cv2
import numpy as np

if __name__ == '__main__':
    img = cv2.imread('D:\Code\BNGU_freshman02\image.png')
    # 如果图像路径错误或文件不存在，cv.imread() 会返回 None
    if img is None:
        # 打印错误信息
        print("Error: Could not load image.")
        # 退出程序
        exit()
        # 获取hsv的取值
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_h, img_s, img_v = cv2.split(img_hsv)
    # 阈值化处理，提取白色
    mask_h = cv2.inRange(img_h, 0, 255)
    mask_s = cv2.inRange(img_s, 0, 255)
    mask_v = cv2.inRange(img_v, 250, 255)
    # 对hsv的mask取与操作
    mask_h_and_s = cv2.bitwise_and(mask_h, mask_s)
    mask = cv2.bitwise_and(mask_h_and_s, mask_v)
    # 在mask的位置对两个图像取与，获得特定的图像
    img_out = cv2.bitwise_and(img, img, mask=mask)

    gray = cv2.cvtColor(img_out, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
    # 提取轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # 多边形拟合
    for contour in contours:
        # 计算每个封闭的contour的周长，乘0.03赋值给epsilon作为拟合的精度参数
        epsilon = 0.03 * cv2.arcLength(contour, True)
        # 对contour做多边形逼近，epsilon定义了原始轮廓和逼近多边形之间的最大距离，
        # epsilon越小逼近的多边形就越接近原始的轮廓
        approx = cv2.approxPolyDP(contour, epsilon, True)
        # 计算一个简单的边界框
        x, y, w, h = cv2.boundingRect(contour)
        # 画出边界框
        cv2.rectangle(img_out, (x, y), (x + w, y + h), (0, 255, 0), 3)

    img = cv2.bitwise_or(img, img_out, mask=None)
    cv2.imshow("Axis-Aligned Bounding Box", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
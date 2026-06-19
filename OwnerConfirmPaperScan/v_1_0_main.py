import cv2
import numpy as np
import pytesseract
import easyocr
import os

# Tesseract 경로 설정
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def align_images(image_path, template_path):
    img = cv2.imread(image_path)
    template = cv2.imread(template_path)
    
    if img is None or template is None:
        raise FileNotFoundError("이미지 파일을 찾을 수 없습니다. 경로와 파일명을 확인해 주세요.")
        
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(img_gray, None)
    kp2, des2 = orb.detectAndCompute(template_gray, None)
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    
    good_matches = matches[:int(len(matches) * 0.15)]
    
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    h, w, c = template.shape
    aligned_img = cv2.warpPerspective(img, M, (w, h))
    
    print(f"   👉 [참고] 현재 이미지의 실제 크기: 가로 {w}px, 세로 {h}px")
    return aligned_img

def analyze_roi(aligned_img, roi_coords, threshold_ratio=0.04, is_signature=False):
    x, y, w, h = roi_coords
    img_h, img_w = aligned_img.shape[:2]
    
    # [에러 방지] 좌표가 이미지 밖으로 튀어나가면 안전하게 False 처리
    if x + w > img_w or y + h > img_h or x < 0 or y < 0:
        print(f"   ⚠️ [경고] 지정된 좌표(x:{x}, y:{y})가 이미지 크기({img_w}x{img_h})를 벗어났습니다. 좌표를 수정해 주세요!")
        return False
        
    roi = aligned_img[y:y+h, x:x+w]
    
    if roi.size == 0:
        return False
        
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    total_pixels = w * h
    ink_pixels = cv2.countNonZero(thresh)
    ratio = ink_pixels / total_pixels
    
    # 서명이나 날짜처럼 글씨를 쓰는 곳은 기준치를 조금 더 낮춰서 민감하게 잡아냅니다.
    limit = 0.015 if is_signature else threshold_ratio
    return ratio > limit

def validate_document(aligned_img):
    alerts = []
    
    # ----------------------------------------------------
    # 🎯 그림판으로 측정한 실제 좌표를 넣는 곳
    # 형식: (x좌표, y좌표, 가로크기, 세로크기)
    # ----------------------------------------------------
    company_rois = {
        1: {"yes": (400, 131, 15, 10), "no": (439, 132, 15, 10)},
        2: {"yes": (400, 180, 15, 10), "no": (439, 181, 15, 10)},
        3: {"yes": (400, 192, 15, 10), "no": (439, 193, 15, 10)},
        4: {"yes": (400, 210, 15, 10), "no": (439, 210, 15, 10)},
        5: {"yes": (400, 226, 15, 10), "no": (439, 226, 15, 10)},
        6: {"yes": (400, 244, 15, 10), "no": (439, 243, 15, 10)},
        7: {"yes": (400, 269, 15, 10), "no": (439, 270, 15, 10)},
        8: {"yes": (400, 294, 15, 10), "no": (439, 297, 15, 10)},
        9: {"yes": (400, 314, 15, 10), "no": (439, 313, 15, 10)},
    }
    
    youth_rois = {
        1: (443, 365, 15, 10),
        2: (443, 390, 15, 10),
        3: (443, 416, 15, 10),
        4: (443, 437, 15, 10),
        5: (443, 454, 15, 10),
        6: (443, 471, 15, 10),
        7: (443, 487, 15, 10),
        8: (443, 503, 15, 10),
        9: (443, 519, 15, 10),
        10: (443, 547, 15, 10),
        11: (443, 576, 15, 10)
    }
    
    penalty_yes_roi = (393, 618, 15, 10)
    penalty_no_roi = (435, 618, 15, 10)
    
# [수정됨] 년, 월, 일 각각의 작성 공간 좌표 (임시 좌표)
    date_rois = {
        "year": (367, 627, 52, 13),  # '년' 적는 칸
        "month": (427, 628, 23, 11), # '월' 적는 칸
        "day": (454, 625, 23, 15)    # '일' 적는 칸
    }
    
    # 확인자 서명란
    signature_roi = (329, 638, 90, 25)
    
    # ----------------------------------------
    # [로직 검증 수행]
    # ----------------------------------------
    missing_company_check = False
    for num, rois in company_rois.items():
        is_yes = analyze_roi(aligned_img, rois["yes"])
        is_no = analyze_roi(aligned_img, rois["no"])
        
        if not is_yes and not is_no:
            missing_company_check = True
        elif is_yes:
            alerts.append(f"확인필요.(사유: 지원제외기업 관련 체크 란에 '예'에 체크 사항([{num}] 번)이 있음)")
            
    if missing_company_check:
        alerts.append("지원제외기업 관련 체크 란에 누락이있습니다.")
        
    missing_youth = []
    for num, roi in youth_rois.items():
        if not analyze_roi(aligned_img, roi):
            missing_youth.append(str(num))
            
    if missing_youth:
        alerts.append(f"지원제외 청년 항목 관련 ({', '.join(missing_youth)})번 항목 체크가 누락되었습니다.")
        
    penalty_yes = analyze_roi(aligned_img, penalty_yes_roi)
    penalty_no = analyze_roi(aligned_img, penalty_no_roi)
    if penalty_yes or (not penalty_yes and not penalty_no):
        alerts.append("제일 하단의 체크사항 확인 필요.")
        
# [수정됨] 날짜 누락 검사 (년, 월, 일 중 하나라도 비어있으면 알림)
    missing_date = False
    for key, roi in date_rois.items():
        # 날짜란도 글씨를 쓰는 곳이므로 민감도를 높이기 위해 is_signature=True 적용
        if not analyze_roi(aligned_img, roi, is_signature=True):
            missing_date = True
            break # 하나라도 누락되면 더 이상 검사하지 않고 반복문 탈출
            
    if missing_date:
        alerts.append("날짜 기입을 누락하였습니다.")
        
    # 서명 누락 검사
    if not analyze_roi(aligned_img, signature_roi, is_signature=True):
        alerts.append("확인자(대표자의) 서류 직인(또는 서명)이 누락되었습니다.")
        
    return alerts

if __name__ == "__main__":
    input_image = "user_submitted_form.jpg.jpg" 
    template_image = "clean_blank_form.PNG.PNG"   
    
    try:
        print("[1/3] 이미지 자동 정렬 중...")
        aligned_document = align_images(input_image, template_image)
        
        print("[2/3] 서류 누락 검증 및 검사 중...")
        validation_results = validate_document(aligned_document)
        
        print("\n[3/3] 검증 완료! 결과:")
        print("=================================")
        if not validation_results:
            print("정상 문서: 확인 필요한 항목이 없습니다.")
        else:
            for error in validation_results:
                print(f"- {error}")
        print("=================================")
                
    except Exception as e:
        print(f"오류 발생: {e}")
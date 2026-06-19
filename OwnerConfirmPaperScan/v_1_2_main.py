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
    
    return aligned_img

# [핵심 업그레이드] 원본 양식(template_img)을 함께 받아서 인쇄된 선을 지웁니다!
def analyze_roi(aligned_img, template_img, roi_coords, debug_img, threshold_ratio=0.01, is_signature=False):
    x, y, w, h = roi_coords
    img_h, img_w = aligned_img.shape[:2]
    
    if x + w > img_w or y + h > img_h or x < 0 or y < 0:
        return False
        
    roi_aligned = aligned_img[y:y+h, x:x+w]
    roi_template = template_img[y:y+h, x:x+w]
    
    if roi_aligned.size == 0:
        return False
        
    gray_aligned = cv2.cvtColor(roi_aligned, cv2.COLOR_BGR2GRAY)
    gray_template = cv2.cvtColor(roi_template, cv2.COLOR_BGR2GRAY)
    
    # 노이즈를 줄이기 위해 이미지를 살짝 부드럽게 만듭니다.
    gray_aligned = cv2.GaussianBlur(gray_aligned, (5, 5), 0)
    gray_template = cv2.GaussianBlur(gray_template, (5, 5), 0)
    
    # [차영상 기법 마법] 작성된 문서에서 원본 빈 양식을 뺍니다! (인쇄된 괄호 완벽 제거)
    diff = cv2.absdiff(gray_aligned, gray_template)
    
    # 차이가 있는 부분(즉, 펜으로 새로 적은 부분)만 하얗게 추출합니다.
    _, thresh = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    total_pixels = w * h
    ink_pixels = cv2.countNonZero(thresh)
    ratio = ink_pixels / total_pixels
    
    # 인쇄된 선이 지워졌으므로, 펜 자국이 0.5%만 있어도 예민하게 합격 처리합니다!
    limit = 0.005 if is_signature else threshold_ratio
    is_checked = ratio > limit
    
    color = (0, 255, 0) if is_checked else (0, 0, 255)
    cv2.rectangle(debug_img, (x, y), (x+w, y+h), color, 1)
    
    return is_checked

def validate_document(aligned_img, template_img, debug_img):
    alerts = []
    
    # ----------------------------------------------------
    # 🎯 [필수] 여기에 질문자님이 찾아두셨던 진짜 좌표들을 다시 넣어주세요!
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
    
    date_rois = {
        "year": (367, 627, 52, 13),  # 👉 '년' 
        "month": (427, 628, 23, 11), # 👉 '월' 
        "day": (454, 625, 23, 15)     # 👉 '일' 
    }
    
    signature_roi =  (329, 638, 90, 25)
    
    # ----------------------------------------
    missing_company_check = False
    for num, rois in company_rois.items():
        is_yes = analyze_roi(aligned_img, template_img, rois["yes"], debug_img)
        is_no = analyze_roi(aligned_img, template_img, rois["no"], debug_img)
        
        if not is_yes and not is_no:
            missing_company_check = True
        elif is_yes:
            alerts.append(f"확인필요.(사유: 지원제외기업 관련 체크 란에 '예'에 체크 사항([{num}] 번)이 있음)")
            
    if missing_company_check:
        alerts.append("지원제외기업 관련 체크 란에 누락이있습니다.")
        
    missing_youth = []
    for num, roi in youth_rois.items():
        if not analyze_roi(aligned_img, template_img, roi, debug_img):
            missing_youth.append(str(num))
            
    if missing_youth:
        alerts.append(f"지원제외 청년 항목 관련 ({', '.join(missing_youth)})번 항목 체크가 누락되었습니다.")
        
    penalty_yes = analyze_roi(aligned_img, template_img, penalty_yes_roi, debug_img)
    penalty_no = analyze_roi(aligned_img, template_img, penalty_no_roi, debug_img)
    if penalty_yes or (not penalty_yes and not penalty_no):
        alerts.append("제일 하단의 체크사항 확인 필요.")
        
    missing_date = False
    for key, roi in date_rois.items():
        if not analyze_roi(aligned_img, template_img, roi, debug_img, is_signature=True):
            missing_date = True
            break 
            
    if missing_date:
        alerts.append("날짜 기입을 누락하였습니다.")
        
    if not analyze_roi(aligned_img, template_img, signature_roi, debug_img, is_signature=True):
        alerts.append("확인자(대표자의) 서류 직인(또는 서명)이 누락되었습니다.")
        
    return alerts

if __name__ == "__main__":
    input_image = "user_submitted_form.jpg.jpg" 
    template_image = "clean_blank_form.PNG.PNG"   
    
    try:
        print("[1/3] 이미지 자동 정렬 중...")
        aligned_document = align_images(input_image, template_image)
        
        # [수정됨] 원본 양식을 코드로 불러옵니다.
        template_document = cv2.imread(template_image)
        
        debug_output_img = aligned_document.copy()
        
        print("[2/3] 서류 누락 검증 및 시각화 이미지 생성 중...")
        # template_document를 넘겨줍니다.
        validation_results = validate_document(aligned_document, template_document, debug_output_img)
        
        cv2.imwrite("debug_result.jpg", debug_output_img)
        
        print("\n[3/3] 검증 완료! 결과:")
        print("=================================")
        if not validation_results:
            print("정상 문서: 확인 필요한 항목이 없습니다.")
        else:
            for error in validation_results:
                print(f"- {error}")
        print("=================================")
        print("💡 [안내] 폴더 안에 'debug_result.jpg' 파일이 생성되었습니다! 확인해 보세요.")
                
    except Exception as e:
        print(f"오류 발생: {e}")
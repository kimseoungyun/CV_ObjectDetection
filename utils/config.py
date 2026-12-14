voc_classes = ['aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair',
               'cow', 'diningtable', 'dog', 'horse',
               'motorbike', 'person', 'pottedplant',
               'sheep', 'sofa', 'train', 'tvmonitor']

def config(first_scale=30, square_only=False):
    if not 0 < first_scale < 60:
        raise ValueError("first_scale must be in (0,60)")
    ssd_cfg = {
        'num_classes': 21,  # 배경 클래스를 포함한 총 클래스 수
        'input_size': 300,  # 이미지의 입력 크기
        'bbox_aspect_num': [4, 6, 6, 6, 4, 4],  # 출력할 DBox의 화면비의 종류
        'feature_maps': [38, 19, 10, 5, 3, 1],  # 각 source의 이미지 크기
        'steps': [8, 16, 32, 64, 100, 300],
        'min_sizes': [first_scale, 60, 111, 162, 213, 264],  # DBOX의 크기(최소)
        'max_sizes': [60, 111, 162, 213, 264, 315],  # DBOX의 크기(최대)
        'aspect_ratios': [[2], [2, 3], [2, 3], [2, 3], [2], [2]],
    }


    # SSD 네트워크 모델
    if square_only:
        ssd_cfg['first_square'] = first_scale
        ssd_cfg['min_sizes'][0] = 30
    return ssd_cfg

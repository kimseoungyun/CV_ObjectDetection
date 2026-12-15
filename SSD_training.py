from utils.config import config, voc_classes
# 패키지 import
import argparse
from pathlib import Path
import random
import time
import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.optim as optim
import torch.utils.data as data

from utils.ssd_model import SSD
from utils.ssd_model import make_datapath_list, VOCDataset, DataTransform, Anno_xml2list, od_collate_fn
from utils.ssd_model import MultiBoxLoss



# ssd의 기타 네트워크의 가중치는 He의 초기치로 초기화
def weights_init(m):
    if isinstance(m, nn.Conv2d):
            init.kaiming_normal_(m.weight.data)
    #if m.bias is not None:  # 바이어스 항이 있는 경우
    #    nn.init.constant_(m.bias, 0.0)
    #Modification by Young
    for name, param in m.named_parameters():
        if 'bias' in name:  # 바이어스 항이 있는 경우, bias의 가중치를 0.0으로 설정
            nn.init.constant_(param, 0.0)


# loading pretrained weights for learning the SSD network
#Modification by Young
def train_model(net, dataloaders_dict, criterion, optimizer, start_epoch, end_epoch, output, interval):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("사용 중인 장치:", device)
    # 네트워크를 GPU로
    net.to(device)

    # 네트워크가 어느 정도 고정되면, 고속화시킨다
    torch.backends.cudnn.benchmark = False

    # 반복자의 카운터 설정
    iteration = 1
    epoch_train_loss = 0.0  # epoch의 손실합
    epoch_val_loss = 0.0  # epoch의 손실합
    logs = []

    # epoch 루프
    for epoch in range(start_epoch, end_epoch):

        # 시작 시간을 저장
        t_epoch_start = time.time()
        t_iter_start = time.time()

        print('-------------')
        print('Epoch {}/{}'.format(epoch+1, end_epoch))
        print('-------------')

        # epoch별 훈련 및 검증을 루프
        validate = (epoch + 1) % interval == 0 or epoch + 1 == end_epoch
        for phase in ['train', 'val']:
            if phase == 'train':
                net.train()  # 모델을 훈련모드로
                print('(train)')
            else:
                if validate:
                    net.eval()   # 모델을 검증모드로
                    print('-------------')
                    print('(val)')
                else:
                    # 검증은 10번에 1번만 실시
                    continue

            # 데이터 로더에서 minibatch씩 꺼내 루프
            iterator = tqdm.tqdm(dataloaders_dict[phase]) # ➊ 학습 로그 출력
            #for images, targets in dataloaders_dict[phase]:
            for images, targets in iterator:
                # GPU를 사용할 수 있으면, GPU에 데이터를 보낸다
                images = images.to(device)
                targets = [ann.to(device)
                           for ann in targets]  # 리스트의 각 요소의 텐서를 GPU로

                if phase == 'train':
                    # optimizer를 초기화
                    optimizer.zero_grad()

                    # 'with torch.set_grad_enabled()' 문장을  validation시나 inference 시에
                    # with torch.no_grad()을 도입하여 최신 pytorch 문법에 맞게 수정함
                    #with torch.set_grad_enabled(phase == 'train'):

                    # 순전파(forward) 계산
                    outputs = net(images)

                    # 손실 계산
                    loss_l, loss_c = criterion(outputs, targets)
                    loss = loss_l + loss_c

                    # 훈련시에는 역전파(Backpropagation)

                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite SSD loss")
                    loss.backward()  # 경사 계산

                    # 경사가 너무 커지면 계산이 불안정해지므로, clip에서 최대라도 경사 2.0에 고정
                    nn.utils.clip_grad_value_(
                        net.parameters(), clip_value=2.0)

                    optimizer.step()  # 파라미터 갱신

                    # ❷ tqdm이 출력할 문자열
                    #iterator.set_description(f"epoch:{epoch+1} loss:{loss.item()}")
                    #if (iteration % 10 == 0):  # 10iter에 한 번, loss를 표시
                    t_iter_finish = time.time()
                    duration = t_iter_finish - t_iter_start
                        #print('반복 {} || Loss: {:.4f} || iter: {:.4f} sec.'.format(
                        #    iteration, loss.item(), duration))
                    iterator.set_description('반복 {} || Loss: {:.4f} || iter: {:.4f} sec.'.format(
                        iteration, loss.item(), duration))
                    t_iter_start = time.time()

                    epoch_train_loss += loss.item()
                    iteration += 1

                # 검증시
                else:
                    with torch.no_grad():
                        # 순전파(forward) 계산
                        outputs = net(images)

                        # 손실 계산
                        loss_l, loss_c = criterion(outputs, targets)
                        loss = loss_l + loss_c
                        epoch_val_loss += loss.item()

        # epoch의 phase 당 loss와 정답률
        t_epoch_finish = time.time()
        print('-------------')
        print('epoch {} || Epoch_TRAIN_Loss:{:.4f} ||Epoch_VAL_Loss:{:.4f}'.format(
            epoch+1, epoch_train_loss, epoch_val_loss if validate else float("nan")))
        print('timer:  {:.4f} sec.'.format(t_epoch_finish - t_epoch_start))
        t_epoch_start = time.time()

        # 로그를 저장
        log_epoch = {'epoch': epoch+1,
                     'train_loss': epoch_train_loss, 'val_loss': epoch_val_loss if validate else None}
        logs.append(log_epoch)
        df = pd.DataFrame(logs)
        df.to_csv(output / "log_output.csv", index=False)

        epoch_train_loss = 0.0  # epoch의 손실합
        epoch_val_loss = 0.0  # epoch의 손실합

        # 네트워크를 저장한다
        if validate:
            torch.save(net.state_dict(), output / f"ssd300_{epoch+1}.pth")


def main():
    parser = argparse.ArgumentParser(description="Train SSD300 on VOC 2012")
    parser.add_argument("--voc", type=Path, required=True)
    init_source = parser.add_mutually_exclusive_group(required=True)
    init_source.add_argument("--vgg", type=Path)
    init_source.add_argument("--weights", type=Path)
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=280)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("runs/ssd300"))
    parser.add_argument("--first-scale", type=float, default=30)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--square-only", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    config(args.first_scale, args.square_only)
    if min(args.epochs, args.batch_size, args.interval) < 1 or args.start_epoch < 0:
        parser.error("Use positive counts and a nonnegative start epoch.")
    if args.start_epoch and not args.weights:
        parser.error("--start-epoch requires --weights")
    for path in [args.weights or args.vgg, args.voc / "ImageSets/Main/train.txt", args.voc / "ImageSets/Main/val.txt"]:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory to preserve previous runs.")
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. 난수 시드 설정
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)


    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 2. Dataset과 DataLoader를 작성한다

    # 파일 경로 리스트를 취득
    rootpath = args.voc.as_posix().rstrip("/") + "/"
    train_img_list, train_anno_list, val_img_list, val_anno_list = make_datapath_list(
        rootpath)

    # Dataset 작성
    color_mean = (104, 117, 123)  # (BGR) 색의 평균값
    input_size = 300  # 이미지의 input 크기를 300×300으로 설정

    train_dataset = VOCDataset(train_img_list, train_anno_list, phase="train", transform=DataTransform(
        input_size, color_mean), transform_anno=Anno_xml2list(voc_classes))

    val_dataset = VOCDataset(val_img_list, val_anno_list, phase="val", transform=DataTransform(
        input_size, color_mean), transform_anno=Anno_xml2list(voc_classes))


    # DataLoader를 작성
    batch_size = args.batch_size

    train_dataloader = data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=od_collate_fn)

    val_dataloader = data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=od_collate_fn)

    # 사전 오브젝트로 정리
    dataloaders_dict = {"train": train_dataloader, "val": val_dataloader}



    # 3. 네트워크 모델을 작성한다

    # SSD300 설정
    ssd_cfg = config(args.first_scale, args.square_only)
    import json
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf8")
    net = SSD(phase="train", cfg=ssd_cfg)


    net.to(device)
    start_epoch = args.start_epoch
    end_epoch = start_epoch + args.epochs
    if args.weights:
        net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    else:
        net.vgg.load_state_dict(torch.load(args.vgg, map_location="cpu", weights_only=True))
        net.extras.apply(weights_init)
        net.loc.apply(weights_init)
        net.conf.apply(weights_init)

    criterion = MultiBoxLoss(jaccard_thresh=0.5, neg_pos=3, device=device)

    # 최적화 기법의 설정
    optimizer = optim.SGD(net.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=args.weight_decay)  #5e-4에서 5e-2로 수정


    # 5. 학습 및 검증을 실시

    # 모델을 학습시키는 함수 작성
    train_model(net, dataloaders_dict, criterion, optimizer, start_epoch, end_epoch, args.output, args.interval)


if __name__ == "__main__":
    main()

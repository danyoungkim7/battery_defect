import torch

def calculate_counts(logits, masks, threshold=0.5):

    probs = torch.sigmoid(logits)
    preds = probs >= threshold
    targets = masks.bool()

    tp = (preds & targets).sum().item()
    fp = (preds & ~targets).sum().item()
    fn = (~preds & targets).sum().item()
    tn = (~preds & ~targets).sum().item()

    return tp, fp, fn, tn


def calculate_metrics(tp, fp, fn, tn):

    eps = 1e-8

    return {
        'dice': 2 * tp / (2 * tp + fp + fn + eps),
        'iou': tp / (tp + fp + fn + eps),
        'precision': tp / (tp + fp + eps),
        'recall': tp / (tp + fn + eps)
    }


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    total_loss = 0.0

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        # 1. 이전 기울기 초기화
        optimizer.zero_grad()

        # 2. 순전파
        logits = model(images)

        # 3. 손실 계산
        loss = criterion(logits, masks)

        # 4. 역전파
        loss.backward()

        # 5. 가중치 업데이트
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def validate_one_epoch(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits, masks)

            total_loss += loss.item() * images.size(0)

            tp, fp, fn, tn = calculate_counts(logits, masks)

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

    metrics = calculate_metrics(
        total_tp, total_fp, total_fn, total_tn
    )

    metrics['loss'] = total_loss / len(loader.dataset)

    return metrics
import os
import torch
import numpy as np
from os.path import expanduser


def resolve_cifar10_root(data_root_arg):
    """Backward-compatible alias for CIFAR-10."""
    return resolve_cifar_root(data_root_arg, dataset="CIFAR10")


def resolve_cifar_root(data_root_arg, dataset="CIFAR10"):
    """
    torchvision.datasets.CIFAR* expects `root` such that `root/<batch_dir>/` exists.

    batch_dir = cifar-10-batches-py (CIFAR-10) or cifar-100-python (CIFAR-100).

    Common layouts (all accepted):
      DATA_ROOT/cifar-100-python/
      DATA_ROOT/CIFAR-100Dataset/cifar-100-python/
      .../CIFAR-100Dataset/cifar-100-python/cifar-100-python/  (tar extract quirk)

    Note: .tar.gz alone is NOT enough — extract the archive first.
    Returns (root, download_flag).
    """
    dataset = str(dataset).upper()
    if dataset not in ("CIFAR10", "CIFAR100"):
        raise ValueError("dataset must be CIFAR10 or CIFAR100, got {}".format(dataset))
    batch_dir = "cifar-10-batches-py" if dataset == "CIFAR10" else "cifar-100-python"
    nested_name = "CIFAR-10Dataset" if dataset == "CIFAR10" else "CIFAR-100Dataset"
    tar_name = "cifar-10-python.tar.gz" if dataset == "CIFAR10" else "cifar-100-python.tar.gz"

    if not data_root_arg or not str(data_root_arg).strip():
        return expanduser("~"), True
    root = os.path.abspath(os.path.expanduser(str(data_root_arg).strip()))

    candidates = [
        root,
        os.path.join(root, nested_name),
        os.path.dirname(root),
        os.path.join(os.path.dirname(root), nested_name),
    ]
    def _has_cifar_batches(batch_root):
        """True if CIFAR-10 or CIFAR-100 files live directly under batch_root."""
        cifar100_ok = any(
            os.path.exists(os.path.join(batch_root, name))
            for name in ("meta", "train", "test")
        )
        cifar10_ok = any(
            os.path.exists(os.path.join(batch_root, name))
            for name in (
                "batches.meta",
                "data_batch_1",
                "test_batch",
                "file.txt-00000-32x32x3",
            )
        )
        return cifar100_ok or cifar10_ok

    seen = set()
    for base in candidates:
        if base in seen:
            continue
        seen.add(base)
        direct = os.path.join(base, batch_dir)
        if os.path.isdir(direct) and _has_cifar_batches(direct):
            return base, False
        double = os.path.join(base, batch_dir, batch_dir)
        if os.path.isdir(double) and _has_cifar_batches(double):
            return os.path.join(base, batch_dir), False

    tar_hints = []
    for base in (root, os.path.join(root, nested_name), os.path.dirname(root)):
        tar_path = os.path.join(base, tar_name)
        if os.path.isfile(tar_path):
            tar_hints.append(tar_path)

    msg = (
        "{dataset} data not found. torchvision needs a folder named '{batch_dir}/', "
        "not a .tar.gz file.\n"
        "You passed --data_root={root}\n"
        "Checked (examples): {root}/{batch_dir} , {nested}/{batch_dir}\n"
    ).format(
        dataset=dataset, batch_dir=batch_dir, root=root, nested=os.path.join(root, nested_name)
    )
    if tar_hints:
        msg += (
            "Found archive only: {tar}\n"
            "Extract in Colab, e.g.:\n"
            "  import tarfile\n"
            "  tarfile.open('{tar}','r:gz').extractall('{dest}')\n"
            "Then set DATA_ROOT so that {{dest}}/cifar-100-python exists.\n"
        ).format(tar=tar_hints[0], dest=os.path.dirname(tar_hints[0]))
    raise FileNotFoundError(msg)


def normalization_defaults(dataset="CIFAR10"):
    """Default mean/std for spikeAttack (matches hybrid-snn-conversion for CIFAR-100)."""
    dataset = str(dataset).upper()
    if dataset == "CIFAR100":
        return [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
    if dataset == "NMNIST":
        return [0.0, 0.0], [1.0, 1.0]
    return [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

def Accuracy(output, labels, topk=1):
    _, pred = output.topk(topk, 1, True, True)
    pred    = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))
    return correct[:1].view(-1).float().sum(0, keepdim=True)

def other_classes(num_classes, class_id):
    """
    Returns  a list of classes in [0,...num_classes-1]
    excluding the class_id
    """
    if class_id>=num_classes or class_id<0:
        raise ValueError("class_id must be within [0,...,num_classes-1]")
    results = list(range(num_classes))
    results.remove(class_id)
    return results
    
def random_targets(num_classes, correct_labels, seed):
    """
    Create a list of random labels which are different from correct_labels.
    This is used as target during the loss calculation of
    targeted adversarial attacks.
    :param correct_labels: the correct labels, 1-by-N array.
    :param num_classes: number of classes
    :return: 1-by-N array.
    """
    np.random.seed(seed)
    if len(correct_labels.shape)>1:
        raise ValueError("correct_labels must be a 1-D vecotr")
    result = np.zeros(correct_labels.shape, dtype=np.int)
    class_id = 0
    for class_id in range(num_classes):
        #Find labels with class_id
        labels_class_id = np.multiply((correct_labels==class_id),1) 
        num_labels = torch.sum(labels_class_id)
        possible_targets = other_classes(num_classes, class_id)

        if num_labels>0:
            result[correct_labels==class_id]= np.random.choice(possible_targets, num_labels.numpy())
    return torch.from_numpy(result)

def normalization_function(x, mean, std):
    """
    Normalizes input variable with a mean and std.
    output = (input-mean)/std
    :param x: input data, channel-first image tensor
    :param mean: mean of all the input channels
    :param std: standard deviation of all the input channels
    """
    channels = x.size(1)
    assert len(mean) == channels, 'Expected {} mean values, got {}'.format(channels, len(mean))
    assert len(std) == channels, 'Expected {} std values, got {}'.format(channels, len(std))
    img_dims = x.size()[1:] # 1st dimension is batchsize
    device = x.device
    dtype = x.dtype
    mean_expanded = torch.tensor(mean, device=device, dtype=dtype).view(channels, 1, 1)
    mean_expanded = mean_expanded.expand(channels, img_dims[1], img_dims[2])
    std_expanded = torch.tensor(std, device=device, dtype=dtype).view(channels, 1, 1)
    std_expanded = std_expanded.expand(channels, img_dims[1], img_dims[2])
    normalized_tensor = x.sub(mean_expanded.expand_as(x)).div(std_expanded.expand_as(x))
    return normalized_tensor


import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from torch._C import Generator
import torch.nn as nn
import random
import numpy as np
from utils.parser import args
from utils import logger, Trainer, Tester
from utils import init_device, init_model, FakeLR, WarmUpCosineAnnealingLR
# from dataset import Cost2100DataLoader
from CsiDataset import CsiNetDataset
from torch.utils.data import DataLoader

import warnings
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    logger.info('=> PyTorch Version: {}'.format(torch.__version__))

    # Environment initialization
    device, pin_memory = init_device(args.seed, args.cpu, args.gpu, args.cpu_affinity)

    # Create the data loader
    # train_loader, val_loader, test_loader = Cost2100DataLoader(
    #     root=args.data_dir,
    #     batch_size=args.batch_size,
    #     num_workers=args.workers,
    #     pin_memory=pin_memory,
    #     scenario=args.scenario)()
    set_seed(args.seed)
    full_dataset = CsiNetDataset(
        scene_range=range(1, 21), 
        pos_range=range(1, 2001),
    )
    
    generator = torch.Generator()
    generator.manual_seed(args.seed)

    dataset_size = len(full_dataset)
    train_size = int(0.9 * dataset_size)
    val_size = int(0.1 * dataset_size)

    train_dataset, val_dataset= torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator = generator
    )

    # 创建数据加载器
    batch_size = 100
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Define model
    model = init_model(args)
    model.to(device)

    # Define loss function
    criterion = nn.MSELoss().to(device)

    # Inference mode
    if args.evaluate:
        Tester(model, device, criterion)(val_loader)
        return

    # Define optimizer and scheduler
    lr_init = 1e-3 if args.scheduler == 'const' else 2e-3
    optimizer = torch.optim.Adam(model.parameters(), lr_init)
    if args.scheduler == 'const':
        scheduler = FakeLR(optimizer=optimizer)
    else:
        scheduler = WarmUpCosineAnnealingLR(optimizer=optimizer,
                                            T_max=args.epochs * len(train_loader),
                                            T_warmup=30 * len(train_loader),
                                            eta_min=5e-5)

    # Define the training pipeline
    trainer = Trainer(model=model,
                      device=device,
                      optimizer=optimizer,
                      criterion=criterion,
                      scheduler=scheduler,
                      resume=args.resume)

    # Start training
    trainer.loop(args.epochs, train_loader, val_loader, val_loader)

    # Final testing
    # loss, rho, nmse = Tester(model, device, criterion)(test_loader)
    # print(f"\n=! Final test loss: {loss:.3e}"
    #       f"\n         test rho: {rho:.3e}"
    #       f"\n         test NMSE: {nmse:.3e}\n")


if __name__ == "__main__":
    main()

import torch
from .base_model import BaseModel
from . import networks
import lpips
import torch
from sklearn.metrics.cluster import normalized_mutual_info_score

lpips_model = lpips.LPIPS(net="vgg").to(device=0)

import torch
import numpy as np
from sklearn.metrics import normalized_mutual_info_score

def compute_nmi(tensor1, tensor2, bins=64):
    """
    计算两个张量的归一化互信息（Normalized Mutual Information, NMI）

    Args:
        tensor1: torch.Tensor
        tensor2: torch.Tensor
        bins: int, 用于量化的bin数

    Returns:
        nmi_value: float
    """
    # 将张量展平为一维向量并转换为 numpy 数组
    flat1 = tensor1.view(-1).cpu().numpy()
    flat2 = tensor2.view(-1).cpu().numpy()

    # 将连续值量化为离散标签（若已是整数可跳过）
    flat1_discrete = np.digitize(flat1, np.histogram_bin_edges(flat1, bins=bins))
    flat2_discrete = np.digitize(flat2, np.histogram_bin_edges(flat2, bins=bins))

    # 计算归一化互信息
    nmi_value = normalized_mutual_info_score(flat1_discrete, flat2_discrete)

    return nmi_value

def  compute_pearson_correlation(tensor1, tensor2):
    # 将张量展平为一维向量
    flat_tensor1 = tensor1.view(-1)
    flat_tensor2 = tensor2.view(-1)

    # 计算皮尔逊相关系数
    pearson_corr = torch.dot(flat_tensor1 - flat_tensor1.mean(), flat_tensor2 - flat_tensor2.mean()) / (
            flat_tensor1.std() * flat_tensor2.std() * flat_tensor1.numel())

    return pearson_corr.item()


def adjust_pearson(PEARSON, threshold=0.9, increase_factor=4, decrease_factor=0.5):
    """
    1
    :param nmi: NMI值
    :param threshold: 阈值，小于该阈值的NMI值将被调整为更小的权重
    :param increase_factor: 大于阈值的NMI值将乘以的系数，增大权重
    :param decrease_factor: 小于阈值的NMI值将乘以的系数，减小权重
    :return: 调整后的权重
    """
    if PEARSON <= threshold:
        return PEARSON * decrease_factor
    else:
        return PEARSON * increase_factor
class Pix2PixModel(BaseModel):
    """ This class implements the pix2pix model, for learning a mapping from input images to output images given paired data.

    The model training requires '--dataset_mode aligned' dataset.
    By default, it uses a '--netG unet256' U-Net generator,
    a '--netD basic' discriminator (PatchGAN),
    and a '--gan_mode' vanilla GAN loss (the cross-entropy objective used in the orignal GAN paper).

    pix2pix paper: https://arxiv.org/pdf/1611.07004.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        For pix2pix, we do not use image buffer
        The training objective is: GAN Loss + lambda_L1 * ||G(A)-B||_1
        By default, we use vanilla GAN loss, UNet with batchnorm, and aligned datasets.
        """
        # changing the default values to match the pix2pix paper (https://phillipi.github.io/pix2pix/)
        parser.set_defaults(norm='batch', netG='unet_256', dataset_mode='aligned')
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='vanilla')
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')

        return parser

    def __init__(self, opt):
        """Initialize the pix2pix class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_GAN', 'G_L1', 'D_real', 'D_fake']
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        self.visual_names = ['real_A', 'fake_B', 'real_B']
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:  # during test time, only load G
            self.model_names = ['G']
        # define networks (both generator and discriminator)
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                      not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)

        if self.isTrain:  # define a discriminator; conditional GANs need to take both input and output images; Therefore, #channels for D is input_nc + output_nc
            self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                                          opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

        if self.isTrain:
            # define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap images in domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        self.fake_B = self.netG(self.real_A)  # G(A)

    def backward_D(self):
        """Calculate GAN loss for the discriminator"""
        # Fake; stop backprop to the generator by detaching fake_B
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)  # we use conditional GANs; we need to feed both input and output to the discriminator
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        # Real
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        # combine loss and calculate gradients
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()



    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        # First, G(A) should fake the discriminator
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        # NMI_value_real = calculate_nmi(self.real_A, self.real_B)
        # NMI1 = adjust_weight(NMI_value_real)
        # NMI_value_fake = calculate_nmi(self.real_B, self.fake_B)
        # NMI2 = adjust_weight(NMI_value_fake)
        # NMI = 0.5 * NMI1 + 0.5 * NMI2
        # print(NMI)

        #皮尔逊系数
        PEARSON_real = compute_pearson_correlation(self.real_A, self.real_B)
        PEARSON_fake = compute_pearson_correlation(self.real_B, self.fake_B)
        PEARSON2 = adjust_pearson(PEARSON_fake)
        #PEARSON = 0.5*PEARSON1 + 0.5*PEARSON2

        L=compute_nmi(self.real_A, self.real_B)

        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        # Second, G(A) = B
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1# * PEARSON
        # combine loss and calculate gradients
        self.lpips_loss = lpips_model(self.fake_B, self.real_B).item()
        self.loss_G = self.loss_G_GAN + PEARSON2 * self.loss_G_L1 + (1-PEARSON_fake)*self.lpips_loss
        #self.loss_G = self.loss_G_GAN + self.loss_G_L1 #+ self.lpips_loss
        #print('pearson_real:',PEARSON1,'pearson_fake',PEARSON2,'pearson',PEARSON)
        #print('G',self.loss_G_GAN, 'L1_loss',PEARSON * self.loss_G_L1, 'lpips_loss',16 * self.lpips_loss,'loss_G',self.loss_G)
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()                   # compute fake images: G(A)
        # update D
        self.set_requires_grad(self.netD, True)  # enable backprop for D
        self.optimizer_D.zero_grad()     # set D's gradients to zero
        self.backward_D()                # calculate gradients for D
        self.optimizer_D.step()          # update D's weights
        # update G
        self.set_requires_grad(self.netD, False)  # D requires no gradients when optimizing G
        self.optimizer_G.zero_grad()        # set G's gradients to zero
        self.backward_G()                   # calculate graidents for G
        self.optimizer_G.step()             # update G's weights

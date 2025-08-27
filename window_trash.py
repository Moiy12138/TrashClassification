# -*- coding: utf-8 -*-
# @Time    : 2023/4/9 15:18
# @File    : window_trash
# @Software: PyCharm
# -*- coding: utf-8 -*-

# 应该在界面启动的时候就将模型加载出来，设置tmp的目录来放中间的处理结果
import shutil
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import sys
import cv2
import torch
import os.path as osp
from train import SELFMODEL
import numpy as np
from torch import nn
from torchutils import get_torch_transforms
from PIL import Image
import time
import pyttsx3
import datetime
import random

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


class MainWindow(QTabWidget):
    # 基本配置不动，然后只动第三个界面
    def __init__(self):
        # 初始化界面
        super().__init__()
        self.setWindowTitle('垃圾分类系统')
        self.resize(1200, 800)# 窗口大小
        self.setWindowIcon(QIcon("images/UI/WHO.png"))
        # 图片读取进程
        self.output_size = 480
        self.img2predict = ""
        self.origin_shape = ()
        self.engine = pyttsx3.init()



        self.classes_names = \
            ['其他垃圾_一次性快餐盒', '其他垃圾_打火机', '其他垃圾_污损塑料', '其他垃圾_烟蒂',
             '其他垃圾_牙签',
             '其他垃圾_破碎花盆及碟碗', '其他垃圾_竹筷', '其他垃圾_笔', '厨余垃圾_剩饭剩菜',
             '厨余垃圾_大骨头',
             '厨余垃圾_水果果皮', '厨余垃圾_水果果肉',
             '厨余垃圾_茶叶渣', '厨余垃圾_菜叶菜根',
             '厨余垃圾_蛋壳', '厨余垃圾_鱼骨', '可回收物_充电宝',
             '可回收物_包', '可回收物_化妆品瓶',
             '可回收物_塑料玩具', '可回收物_塑料碗盆',
             '可回收物_塑料衣架', '可回收物_快递纸袋',
             '可回收物_插头电线', '可回收物_旧衣服',
             '可回收物_易拉罐', '可回收物_枕头',
             '可回收物_毛绒玩具', '可回收物_洗发水瓶',
             '可回收物_玻璃杯', '可回收物_皮鞋',
             '可回收物_砧板', '可回收物_纸板箱', '可回收物_调料瓶',
             '可回收物_酒瓶', '可回收物_金属食品罐',
             '可回收物_锅', '可回收物_食用油桶',
             '可回收物_饮料瓶', '有害垃圾_干电池',
             '有害垃圾_灯', '有害垃圾_电池', '有害垃圾_软膏',
             '有害垃圾_过期药物']

        self.img_size = 224  # todo 图片大小
        self.model_name = 'resnet50d'  # todo 模型名称
        self.model_path = "checkpoints/resnet50d_pretrained_224/resnet50d_29epochs_accuracy0.99970_weights.pth"  # todo  模型路径
        #self.model_name = 'mobilenetv3_small_100'
        #self.model_path = "checkpoints/mobilenetv3_small_100_pretrained_224/mobilenetv3_small_100_26epochs_accuracy0.99449_weights.pth"
        #self.model_name = 'efficientnet_b3a'
        #self.model_path = "checkpoints/efficientnet_b3a_pretrained_224/efficientnet_b3a_26epochs_accuracy0.99872_weights.pth"

        self.num_classes = len(self.classes_names)  # todo 类别数目
        # 加载网络
        model = SELFMODEL(model_name=self.model_name, out_features=self.num_classes, pretrained=False)
        weights = torch.load(self.model_path,map_location=lambda storage, loc: storage)
        model.load_state_dict(weights)
        model.eval()
        model.to(device)
        self.model = model

        # 加载数据处理
        data_transforms = get_torch_transforms(img_size=self.img_size)
        # train_transforms = data_transforms['train']
        self.valid_transforms = data_transforms['val']
        self.initUI()

    '''
    ***界面初始化***
    '''

    def initUI(self):
        # 图片检测子界面
        font_title = QFont('楷体', 16)
        font_main = QFont('楷体', 14)
        # 图片识别界面, 两个按钮，上传图片和显示结果
        img_detection_widget = QWidget()
        img_detection_layout = QVBoxLayout()
        img_detection_title = QLabel("主页")
        img_detection_title.setFont(font_title)
        mid_img_widget = QWidget()
        mid_img_layout = QHBoxLayout()
        self.left_img = QLabel()
        self.right_img = QLabel()
        self.left_img.setPixmap(QPixmap("images/UI/zy.jpg"))
        self.right_img.setPixmap(QPixmap("images/UI/zy.jpg"))
        self.left_img.setAlignment(Qt.AlignCenter)
        self.right_img.setAlignment(Qt.AlignCenter)
        mid_img_layout.addWidget(self.left_img)
        mid_img_layout.addStretch(0)
        # mid_img_layout.addWidget(self.right_img)
        mid_img_widget.setLayout(mid_img_layout)
        up_img_button = QPushButton("上传图片")
        det_img_button = QPushButton("识别")
        up_img_button.clicked.connect(self.upload_img)
        det_img_button.clicked.connect(self.detect_img)
        up_img_button.setFont(font_main)
        det_img_button.setFont(font_main)
        #
        self.rrr = QLabel("等待识别")
        self.rrr.setFont(font_main)
        up_img_button.setStyleSheet("QPushButton{color:white}"
                                    "QPushButton:hover{background-color: rgb(2,110,180);}"
                                    "QPushButton{background-color:rgb(48,124,208)}"
                                    "QPushButton{border:2px}"
                                    "QPushButton{border-radius:5px}"
                                    "QPushButton{padding:5px 5px}"
                                    "QPushButton{margin:5px 5px}")
        det_img_button.setStyleSheet("QPushButton{color:white}"
                                     "QPushButton:hover{background-color: rgb(2,110,180);}"
                                     "QPushButton{background-color:rgb(48,124,208)}"
                                     "QPushButton{border:2px}"
                                     "QPushButton{border-radius:5px}"
                                     "QPushButton{padding:5px 5px}"
                                     "QPushButton{margin:5px 5px}")
        img_detection_layout.addWidget(img_detection_title, alignment=Qt.AlignCenter)
        img_detection_layout.addWidget(mid_img_widget, alignment=Qt.AlignCenter)
        img_detection_layout.addWidget(self.rrr)
        # img_detection_layout.addWidget(self.c1)
        img_detection_layout.addWidget(up_img_button)
        img_detection_layout.addWidget(det_img_button)
        img_detection_widget.setLayout(img_detection_layout)

        # todo 详情界面
        font_main = QFont('楷体', 16)
        about_widget = QWidget()
        real_about_layout = QVBoxLayout()
        grid_widget = QWidget()
        about_layout = QGridLayout()
        name = QLabel("识别结果")
        age = QLabel("简介")
        time = QLabel("处理措施")
        # suggest = QLabel("意义")
        self.result_edit = QLineEdit()
        self.info_edit = QTextEdit()
        self.reason_edit = QTextEdit()
        # self.suggest_edit = QTextEdit()

        about_layout.setSpacing(10)
        about_layout.addWidget(name, 1, 0)
        about_layout.addWidget(self.result_edit, 1, 1)

        about_layout.addWidget(age, 2, 0)
        about_layout.addWidget(self.info_edit, 2, 1)

        about_layout.addWidget(time, 3, 0)
        about_layout.addWidget(self.reason_edit, 3, 1)

        about_title = QLabel('详细结果')
        about_title.setFont(QFont('楷体', 18))
        about_title.setAlignment(Qt.AlignCenter)
        grid_widget.setFont(font_main)
        grid_widget.setLayout(about_layout)
        real_about_layout.addWidget(about_title)
        real_about_layout.addWidget(grid_widget)
        # real_about_layout.addWidget(go_button)
        about_widget.setLayout(real_about_layout)

        #todo Tips 界面
        tips_widget = QWidget() #创建框体
        tips_layout = QVBoxLayout()
        unotext=QWidget()
        uno_layout=QGridLayout()
        self.unotext=QTextEdit()
        uno_layout.addWidget(self.unotext,2,1)
        headtext=QLabel("每日小Tip")
        headtext.setFont(QFont('楷体',25))
        headtext.setAlignment(Qt.AlignCenter)
        unotext.setFont(font_main)
        unotext.setLayout(uno_layout)
        tips_layout.addWidget(headtext)
        tips_layout.addWidget(unotext)
        unodic={0:'去医院做完X光检查之后，X光片都会留给患者,而X光片是属于有害垃圾的！',1:'电视机是可回收物哦!',2:'垃圾分类是一项长期的任务，需要每个人都积极参与和贡献。',
                3:'塑料袋不能直接放入可回收垃圾箱，应该放入干垃圾箱。',4:'厨余垃圾可以用来做肥料，将其处理后可以变成高效的有机肥料。',
                5:'每个城市的垃圾分类规定可能略有不同，应该仔细了解当地的垃圾分类要求。',6:'有些食品包装盒上会标注是否可回收，可回收的包装盒应该放入可回收垃圾箱。',
                7:'餐厨垃圾是垃圾分类中最难处理的一种，应该及时处理以免造成环境污染。',8:'旧衣服、鞋子等纺织品可以通过二手市场或者捐赠机构再利用，不应该随意扔弃。',
                9:'垃圾分类不仅仅是将垃圾分类投放到不同的垃圾箱中，它还包括垃圾分类的前端、中端和后端处理环节。',10:'一些废旧电器和家具可以通过回收站进行回收，也可以在二手市场出售。',
                11:'电子垃圾中的金属元素可以回收利用，如铜、铁、铝等。',12:'一些危险废物，如废油漆、废药品等，应该专门送到危险废物处理厂进行处理。',
                13:'每年的6月5日是世界环境日！',14:'在日常生活中，可以通过减少购物袋的使用、避免浪费食物等方式减少垃圾的产生。',
                15:'大型家电和家具的回收和处理需要专业机构进行，不应该随意丢弃在垃圾桶或路边。',16:'污染源控制是环保的关键，而垃圾分类是减少污染源的一种有效方式。',

                }
        #获取当前日期
        date=int(str(datetime.datetime.now()).split(' ')[0].split('-')[-1])
        self.unotext.setText(f"你知道吗？{unodic[date//2]}")
        tips_widget.setLayout(tips_layout)

        #todo 问答界面
        test_widget=QWidget()
        test_layout=QVBoxLayout()

        test_title=QLabel('分类小能手')
        test_title.setFont(QFont('楷体',18))
        test_title.setFixedSize(1180,50)
        test_title.setAlignment(Qt.AlignCenter)


        test_question=QHBoxLayout()
        self.question_layout=QTextEdit()
        self.question_layout.setFixedSize(1170,400)
        self.question_layout.setFont(QFont('宋体',18))
        test_question.setContentsMargins(0,10,0,10)
        self.question_layout.setAlignment(Qt.AlignCenter)
        test_question.addWidget(self.question_layout)
        self.quesNum=random.randint(1,43)
        self.question_layout.setText(f"请听题:{self.classes_names[self.quesNum].split('_')[-1]}是属于哪种类型的垃圾？")


        test_ans=QHBoxLayout()
        btn_1=QPushButton("厨余垃圾")
        btn_2=QPushButton("可回收物")
        btn_3=QPushButton("有害垃圾")
        btn_4=QPushButton("其他垃圾")
        test_ans.addWidget(btn_1)
        test_ans.addWidget(btn_2)
        test_ans.addWidget(btn_3)
        test_ans.addWidget(btn_4)
        btn_1.clicked.connect(self.question1)
        btn_2.clicked.connect(self.question2)
        btn_3.clicked.connect(self.question3)
        btn_4.clicked.connect(self.question4)



        test_res=QHBoxLayout()
        self.res_layout=QLabel("请选择你的答案")
        self.res_layout.setFont(QFont('楷体',18))
        nextQues = QPushButton("下一个")
        nextQues.clicked.connect(self.nextQuestion)
        test_res.addWidget(self.res_layout)
        test_res.addStretch()
        test_res.addWidget(nextQues)





        test_layout.addWidget(test_title)
        test_layout.addStretch()
        test_layout.addLayout(test_question)#问题
        test_layout.addStretch()
        test_layout.addLayout(test_ans)#答案按钮 4个
        test_layout.addStretch()
        test_layout.addLayout(test_res)#结果
        test_widget.setLayout(test_layout)



        #todo 总体界面
        self.left_img.setAlignment(Qt.AlignCenter)
        self.addTab(img_detection_widget, '图片检测')
        self.addTab(about_widget, '识别详情')
        self.addTab(tips_widget, 'Tips')
        self.addTab(test_widget, '挑战')
        self.setTabIcon(0, QIcon('images/UI/FDJ.png'))
        self.setTabIcon(1, QIcon('images/UI/Deta'
                                 'il.png'))
        self.setTabIcon(2, QIcon('images/UI/TIPs.png'))
        self.setTabIcon(3, QIcon('images/UI/Challenge.png'))

    '''
        ***问答按钮***
    '''
    def question1(self): #"厨余垃圾"
        if self.classes_names[self.quesNum].split('_')[0]=="厨余垃圾":
            self.res_layout.setText("答对啦！")
        else:
            self.res_layout.setText(f"答错咯~{self.classes_names[self.quesNum].split('_')[-1]}属于{self.classes_names[self.quesNum].split('_')[0]}！")
    def question2(self):#"可回收物"
        if self.classes_names[self.quesNum].split('_')[0]=="可回收物":
            self.res_layout.setText("答对啦！")
        else:
            self.res_layout.setText(f"答错咯~{self.classes_names[self.quesNum].split('_')[-1]}属于{self.classes_names[self.quesNum].split('_')[0]}！")
    def question3(self):#有害垃圾
        if self.classes_names[self.quesNum].split('_')[0]=="有害垃圾":
            self.res_layout.setText("答对啦！")
        else:
            self.res_layout.setText(f"答错咯~{self.classes_names[self.quesNum].split('_')[-1]}属于{self.classes_names[self.quesNum].split('_')[0]}！")

    def question4(self):#其他垃圾
        if self.classes_names[self.quesNum].split('_')[0]=="其他垃圾":
            self.res_layout.setText("答对啦！")
        else:
            self.res_layout.setText(f"答错咯~{self.classes_names[self.quesNum].split('_')[-1]}属于{self.classes_names[self.quesNum].split('_')[0]}！")

    def nextQuestion(self):
        self.res_layout.setText("选择你的答案！")
        self.quesNum = random.randint(1, 44)
        self.question_layout.setText(f"请听题:{self.classes_names[self.quesNum].split('_')[-1]}是属于哪种类型的垃圾？")

    '''
    ***上传图片***
    '''

    def upload_img(self):
        # 选择录像文件进行读取
        fileName, fileType = QFileDialog.getOpenFileName(self, 'Choose file', '', '*.jpg *.png *.tif *.jpeg')
        if fileName:
            suffix = fileName.split(".")[-1]
            save_path = osp.join("images/tmp", "tmp_upload." + suffix)
            shutil.copy(fileName, save_path)

            im0 = cv2.imread(save_path)
            resize_scale = self.output_size / im0.shape[0]
            im0 = cv2.resize(im0, (0, 0), fx=resize_scale, fy=resize_scale)
            cv2.imwrite("images/tmp/upload_show_result.jpg", im0)
            # self.right_img.setPixmap(QPixmap("images/tmp/single_result.jpg"))
            self.img2predict = save_path
            self.origin_shape = (im0.shape[1], im0.shape[0])
            self.left_img.setPixmap(QPixmap("images/tmp/upload_show_result.jpg"))
            # todo 上传图片之后右侧的图片重置，
            self.right_img.setPixmap(QPixmap("images/UI/zy.jpg"))
            self.rrr.setText("等待识别")
            self.result_edit.setText("")
            self.info_edit.setText("")
            self.reason_edit.setText("")

    '''
    ***检测图片***
    '''


    def detect_img(self):
        source = self.img2predict  # file/dir/URL/glob, 0 for webcam
        x= cv2.imread(source)
        cv2.imwrite(source, x)
        img = Image.open(source)
        img = self.valid_transforms(img)
        img = img.unsqueeze(0)
        img = img.to(device)
        output = self.model(img)
        label_id = torch.argmax(output).item()
        predict_name = self.classes_names[label_id]
        xiao_name = predict_name.split("_")[-1]
        print(xiao_name)
        self.rrr.setText("当前识别结果为：{}".format(xiao_name))
        #print("say") #语音播报，有问题
        #self.engine.say("当前识别结果为：{}".format(xiao_name))
        self.engine.runAndWait()
        time.sleep(0.5)
        dalei_name = predict_name.split("_")[0]
        self.result_edit.setText(xiao_name)
        if dalei_name == "其他垃圾":
            self.info_edit.setText(
                "该垃圾属于其他垃圾。其他垃圾（上海称干垃圾）包括除上述几类垃圾之外的砖瓦陶瓷、渣土、卫生间废纸、纸巾等难以回收的废弃物及尘土、食品袋（盒）。")
            self.reason_edit.setText("采取卫生填埋可有效减少对地下水、地表水、土壤及空气的污染。")
        elif dalei_name == "厨余垃圾":
            self.info_edit.setText(
                "该垃圾属于厨余垃圾。厨余垃圾（上海称湿垃圾）包括剩菜剩饭、骨头、菜根菜叶、果皮等食品类废物")
            self.reason_edit.setText("经生物技术就地处理堆肥，每吨可生产0.6~0.7吨有机肥料。")
        elif dalei_name == "可回收物":
            self.info_edit.setText("该垃圾属于可回收物。可回收物主要包括废纸、塑料、玻璃、金属和布料五大类。")
            self.reason_edit.setText(
                "这些垃圾通过综合处理回收利用，可以减少污染，节省资源。如每回收1吨废纸可造好纸850公斤，节省木材300公斤，比等量生产减少污染74%；每回收1吨塑料饮料瓶可获得0.7吨二级原料；每回收1吨废钢铁可炼好钢0.9吨，比用矿石冶炼节约成本47%，减少空气污染75%，减少97%的水污染和固体废物。")
        elif dalei_name == "有害垃圾":
            self.info_edit.setText(
                "该垃圾属于有害垃圾。有害垃圾含有对人体健康有害的重金属、有毒的物质或者对环境造成现实危害或者潜在危害的废弃物。包括电池、荧光灯管、灯泡、水银温度计、油漆桶、部分家电、过期药品及其容器、过期化妆品等。")
            self.reason_edit.setText("这些垃圾一般使用单独回收或填埋处理。")

    # 关闭事件 询问用户是否退出
    def closeEvent(self, event):
        reply = QMessageBox.question(self,
                                     '退出',
                                     "是否要退出程序？",
                                     QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.close()
            event.accept()
        else:
            event.ignore()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())

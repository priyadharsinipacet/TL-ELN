import os
import cv2
import numpy as np
import pandas as pd
import popup, result
import tensorflow as tf
from other.root import *
from glob import glob
from colorama import Fore, init
from comparision import ab_comp
from AlexNet import alexnet_
from Ghostnet import ghostnet_
from tensorflow.keras import Model
from matplotlib import pyplot as plt
import Confusion_matrix
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from numpy import mean, median, std, min, max, array as ar
from tensorflow.keras.layers import Dense, Dropout, Input, Conv2D, MaxPooling2D, Flatten, GlobalAveragePooling2D, \
    concatenate, LSTM, Bidirectional, GRU, Conv1D, MaxPooling1D, GlobalAveragePooling1D, Reshape
feat_extraction = False
run = 1
a=0


def full_analysis():
    if feat_extraction:
        from scipy.ndimage import median_filter
        def preprocessing_median(im):
            try:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)  # convert to gray scale image
                pp_img = median_filter(im, size=2)
            except:
                pp_img = median_filter(im, size=2)
            return pp_img.astype('uint8')

        def read_data():

            base_dir = 'Dataset/UCSD_Anomaly_Dataset/UCSDped1'
            test_dir = os.path.join(base_dir, 'Test')
            gt_dir = os.path.join(base_dir, 'GT')

            test_folders = sorted([d for d in os.listdir(test_dir) if d.startswith('Test')])
            img, gt_img, label, bbox = [], [], [], []
            for folder in test_folders:
                test_path = os.path.join(test_dir, folder)
                gt_path = os.path.join(gt_dir, folder + '_gt')

                test_files = sorted(glob(os.path.join(test_path, '*.tif')))  # or *.tif
                gt_files = sorted(glob(os.path.join(gt_path, '*.bmp')))

                for t_img_path, gt_img_path in zip(test_files, gt_files):
                    img.append(cv2.imread(t_img_path, cv2.IMREAD_GRAYSCALE))
                    gt = cv2.imread(gt_img_path, cv2.IMREAD_GRAYSCALE)
                    gt_img.append(gt)

                    # Label: 0 if all zero, else 1
                    lab = 0 if np.sum(gt) == 0 else 1
                    label.append(lab)

                    # Bounding box: from non-zero pixels (anomaly regions)
                    if lab == 1:
                        coords = cv2.findNonZero(gt)
                        x, y, w, h = cv2.boundingRect(coords)
                        bbox.append([x, y, w, h])
            o_img = np.array(img)
            p_img = []
            print('##------Preprocessing-------##')
            for im in o_img:
                pre_img = preprocessing_median(im)
                p_img.append(pre_img)
            pre_img = np.array(p_img)
            np.save('label', np.array(label))
            np.save('org_img', o_img)
            np.save('pre_img', pre_img)
            np.save('bbox', np.array(bbox))
            np.save('gt_img', np.array(gt_img))
        # read_data()
        o_img = np.load('org_img.npy', allow_pickle=True)
        pre_img = np.load('pre_img.npy', allow_pickle=True)

        print('#--------MaskRCNN Segmentation Process--------#')
        from MaskRCNN import mask_rcnn
        def con_maskRcnn():
            conv = []
            for img in pre_img:
                num_classes = 2  # Number of classes, e.g., tumor
                input_shape = (256, 256, 1)  # Input shape of your grayscale images
                model = mask_rcnn(input_shape, num_classes)
                nii_img = img
                test_image = nii_img
                # test_image = cv2.imread("path/to/image.jpg")
                test_image = cv2.resize(test_image, (256, 256))
                test_image = test_image / 255.0  # Normalize to [0, 1]
                test_image = np.expand_dims(test_image, axis=0)
                # Perform segmentation
                rpn_class, rpn_bbox, mask_pred = model.predict(test_image)
                m_pred = np.reshape(mask_pred, (256, 256))
                m_pred = cv2.resize(m_pred, (64, 64))
                conv.append(m_pred)
            return np.array(conv)

        # conv_MaskRcnn = con_maskRcnn()
        # np.save('c_mrcnn', conv_MaskRcnn)
        c_mrcnn = np.load('c_mrcnn.npy', allow_pickle=True)

        from mod_maskRCNN import modified_mask_rcnn
        def imp_maskRcnn():
            imgg = [pre_img, o_img]
            imp_seg = []
            for i in range(len(imgg)):
                img_ = imgg[i]
                imp = []
                for img in img_:
                    num_classes = 2  # Number of classes, e.g., tumor
                    input_shape = (256, 256, 1)  # Input shape of your grayscale images
                    model = modified_mask_rcnn(input_shape, num_classes)
                    nii_img = img
                    test_image = nii_img
                    # test_image = cv2.imread("path/to/image.jpg")
                    test_image = cv2.resize(test_image, (256, 256))
                    test_image = test_image / 255.0  # Normalize to [0, 1]
                    test_image = np.expand_dims(test_image, axis=0)
                    # Perform segmentation
                    rpn_class, rpn_bbox, mask_pred = model.predict(test_image)
                    m_pred = np.reshape(mask_pred[0,:,:,0], (256, 256))
                    m_pred = cv2.resize(m_pred, (64, 64))
                    imp.append(m_pred)
                imp_seg.append(np.array(imp))
            return imp_seg

        # imp_mrcnn = imp_maskRcnn()
        # np.save('imp_mrcnn', imp_mrcnn[0])
        # np.save('imp_mrcnn1', imp_mrcnn[1])
        imp_mrcnn = np.load('imp_mrcnn.npy', allow_pickle=True)
        imp_mrcnn1 = np.load('imp_mrcnn1.npy', allow_pickle=True)

        print('#--------Feature Extraction----------#')
        print('#-----SLBT------#')
        from sklearn.decomposition import PCA
        def con_slbt():
            def getslbtimage(img):
                # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                def get_pixel(img, center, x, y):
                    new_value = 0
                    try:
                        new_value = np.std(img[x][y], center)
                        if img[x][y] >= center:
                            new_value = 1
                    except:
                        pass
                    return new_value

                def slbt_calculated_pixel(img, x, y):
                    center = img[x][y]
                    val_ar = []
                    val_ar.append(get_pixel(img, center, x - 1, y + 1))  # top_right
                    val_ar.append(get_pixel(img, center, x, y + 1))  # right
                    val_ar.append(get_pixel(img, center, x + 1, y + 1))  # bottom_right
                    val_ar.append(get_pixel(img, center, x + 1, y))  # bottom
                    val_ar.append(get_pixel(img, center, x + 1, y - 1))  # bottom_left
                    val_ar.append(get_pixel(img, center, x, y - 1))  # left
                    val_ar.append(get_pixel(img, center, x - 1, y - 1))  # top_left
                    val_ar.append(get_pixel(img, center, x - 1, y))  # top

                    power_val = [1, 2, 4, 8, 16, 32, 64, 128]
                    val = 0
                    for i in range(len(val_ar)): val += val_ar[i] * power_val[i]
                    return val

                height, width = img.shape
                img_slbt = np.zeros((height, width, 3), np.uint8)
                for i in range(0, height):
                    for j in range(0, width):
                        img_slbt[i, j] = slbt_calculated_pixel(img, i, j)
                # cv2.imshow('slbt', img_slbt)
                return img_slbt

            con = []
            for imgg in imp_mrcnn:
                slbt_ = getslbtimage(imgg)
                lbpt_ = np.nan_to_num(np.array(slbt_))
                pca = PCA().fit_transform(lbpt_[:, :, 0])
                slbt = np.histogram(pca)[0]
                con.append(slbt)
            return con

        # conv_slbt = con_slbt()
        # np.save('conv_slbt', np.array(conv_slbt))
        conv_slbt = np.load('conv_slbt.npy', allow_pickle=True)

        def mod_slbt():
            from Mod_SLBT import get_mod_slbt_image
            images = [imp_mrcnn, c_mrcnn]
            modslbt = []
            for i in range(len(images)):
                image = images[i]
                imp = []
                for imgg in image:
                    try: img = cv2.imread(imgg, cv2.IMREAD_GRAYSCALE)  # Read image as grayscale
                    except: img = imgg
                    mod_slbt_image = get_mod_slbt_image(img)
                    pca = PCA().fit_transform(
                        mod_slbt_image.flatten().reshape(-1, 1))  # Apply PCA for dimensionality reduction
                    hist = np.histogram(pca, bins=50)[0]
                    imp.append(hist)
                modslbt.append(np.array(imp))
            return modslbt

        # imp_slbt = mod_slbt()
        # np.save('imp_slbt', np.array(imp_slbt[0]))
        # np.save('imp_slbt1', np.array(imp_slbt[1]))
        imp_slbt = np.load('imp_slbt.npy', allow_pickle=True)
        imp_slbt1 = np.load('imp_slbt1.npy', allow_pickle=True)

        print('-----ResNet Features------')
        from tensorflow.keras.applications.resnet50 import ResNet50
        from tensorflow.keras.models import load_model

        def resnet_process():
            model = ResNet50()
            model.summary()
            # model.save('pre_evaluated/res_model.h5')
            model1 = load_model('pre_evaluated/res_model.h5')
            fet = [imp_mrcnn, c_mrcnn]
            Res_Feat = []
            for feat in fet:
                res_feat = []
                for i, img in enumerate(feat):
                    imgg = np.resize(img, (224, 224, 3))
                    img1 = imgg.reshape(1, imgg.shape[0], imgg.shape[1], imgg.shape[2])
                    RF = model1.predict(img1)
                    pca = PCA().fit_transform(
                        RF.flatten().reshape(-1, 1))  # Apply PCA for dimensionality reduction
                    hist = np.histogram(pca, bins=50)[0]
                    res_feat.append(hist)
                Res_Feat.append(np.array(res_feat))
            return Res_Feat

        # resnet_feat = resnet_process()
        # np.save('resnet_feat', resnet_feat[0])
        # np.save('resnet_feat1', resnet_feat[1])
        resnet_feat = np.load('resnet_feat.npy', allow_pickle=True)
        resnet_feat1 = np.load('resnet_feat1.npy', allow_pickle=True)

        print('-----VGG16 Features------')
        def vgg_process():
            fet = [imp_mrcnn, c_mrcnn]
            vgg_feat = []
            for feat in fet:
                vgg_fet = []
                for i, img in enumerate(feat):
                    # Load the VGG16 model
                    vgg16_model = tf.keras.applications.vgg16.VGG16(include_top=False, weights='imagenet')
                    vgg16__ = vgg16_model(np.resize(img, (1, 256, 256, 3)))
                    vgg16 = vgg16__.numpy()
                    pca = PCA().fit_transform(
                        vgg16.flatten().reshape(-1, 1))  # Apply PCA for dimensionality reduction
                    hist = np.histogram(pca, bins=50)[0]
                    vgg_fet.append(hist)
                vgg_feat.append(np.array(vgg_fet))
            return vgg_feat

        # vgg_featt = vgg_process()
        # np.save('vgg_feat', vgg_featt[0])
        # np.save('vgg_feat1', vgg_featt[1])
        vgg_feat = np.load('vgg_feat.npy', allow_pickle=True)
        vgg_feat1 = np.load('vgg_feat1.npy', allow_pickle=True)

        print('#-------Final Feature-------#')
        f1 = np.concatenate((imp_slbt, resnet_feat, vgg_feat), axis=1) ##proposed
        f2 = np.concatenate((conv_slbt, resnet_feat, vgg_feat), axis=1) ##conv slbt
        f3 = np.concatenate((imp_slbt1, resnet_feat1, vgg_feat1), axis=1) ##conv segmentation
        f4 = imp_mrcnn1 ##without featureextraction
        np.save('FEAT', f1)
        np.save('Feat1', f2)
        np.save('Feat2', f3)
        np.save('Feat3', f4)

    def stat_analysis(xx):
        mn = np.mean(xx, axis=0).reshape(-1, 1)
        mdn = np.median(xx, axis=0).reshape(-1, 1)
        std_dev = np.std(xx, axis=0).reshape(-1, 1)
        min = np.min(xx, axis=0).reshape(-1, 1)
        mx = np.max(xx, axis=0).reshape(-1, 1)
        return np.concatenate((mn, mdn, std_dev, min, mx), axis=1)

    def Bspr1():
        print('Bspr1')
        train_data = X_train.astype('float32')
        test_data = X_test.astype('float32')
        train_data = train_data / np.max(train_data)
        test_data = test_data / np.max(test_data)
        train_x = train_data[:, :, np.newaxis]
        train_y = tf.keras.utils.to_categorical(Y_train)
        test_x = test_data[:, :, np.newaxis]
        test_y = tf.keras.utils.to_categorical(Y_test)
        verbose, epochs, batch_size = 0, 2, 32
        n_timesteps, n_features, n_outputs = train_x.shape[1], train_x.shape[2], train_y.shape[1]
        model = Sequential()
        model.add(Conv1D(32, kernel_size=3, activation='relu', input_shape=(n_timesteps, n_features)))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Conv1D(32, kernel_size=1, activation='relu'))
        model.add(Conv1D(64, kernel_size=1, activation='relu'))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Conv1D(32, kernel_size=1, activation='relu'))
        model.add(Conv1D(64, kernel_size=1, activation='relu'))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Flatten())
        model.add(Dense(100, activation='relu'))
        model.add(Dense(n_outputs, activation='softmax'))
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        print(model.summary())
        model.fit(train_x, train_y, epochs=2, batch_size=batch_size, verbose=0)
        y_predict = np.argmax(model.predict(test_x), axis=-1)
        y_predic = arraY(y_predict, axis=6)
        return Confusion_matrix.confu_matrix(Y_test, y_predic), y_predic

    def Bspr2():
        """Hybrid CNN-BiLSTM classifier."""
        print("Bspr2")
        train_data = X_train.astype('float32') / np.max(X_train)
        test_data = X_test.astype('float32') / np.max(X_test)
        train_x = train_data[:, :, np.newaxis]
        test_x = test_data[:, :, np.newaxis]
        train_y = to_categorical(Y_train)
        model = Sequential([
            # CNN backbone
            Conv1D(64, 3, activation='relu', input_shape=(train_x.shape[1], 1)),
            MaxPooling1D(2),
            Conv1D(128, 3, activation='relu'),
            GlobalAveragePooling1D(),
            # Reshape for LSTM: (128,) → (1, 128)
            Reshape((1, 128), input_shape=(128,)),
            # BiLSTM
            Bidirectional(LSTM(64)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dense(len(np.unique(Y_train)), activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.summary()
        model.fit(train_x, train_y, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
        y_pred = arraY(np.argmax(model.predict(test_x), axis=-1), axis=7)
        return Confusion_matrix.confu_matrix(Y_test, y_pred), y_pred

    def Bi_GRU():
        print('Bi_GRU')
        model = Sequential()
        train_X = X_train.reshape(-1, 1, X_train.shape[1])
        test_X = X_test.reshape(-1, 1, X_train.shape[1])
        pred_test_val = Y_test
        train_X = train_X.astype('float32')
        test_X = test_X.astype('float32')
        model.add(Bidirectional(GRU(64, input_shape=train_X.shape, activation='relu')))
        ln = len(np.unique(Y_train))
        model.add(Dense(ln, activation='softmax'))
        model.compile(loss='sparse_categorical_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
        model.fit(train_X, Y_train, epochs=1, batch_size=5, verbose=0)
        y_predict = arraY(np.argmax(model.predict(test_X), axis=-1), axis=0)
        return Confusion_matrix.confu_matrix(Y_test.reshape(-1, 1), y_predict), y_predict

    def PloyNet_Classify():
        print('PolyNet')
        def PolyNet(input_shape=(224, 224, 3), num_classes=10):
            inputs = Input(shape=input_shape)
            # Convolutional Block 1
            conv1_1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
            conv1_2 = Conv2D(32, (3, 3), activation='relu', padding='same')(conv1_1)
            pool1 = MaxPooling2D(pool_size=(2, 2))(conv1_2)

            # Convolutional Block 2
            conv2_1 = Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
            conv2_2 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv2_1)
            pool2 = MaxPooling2D(pool_size=(2, 2))(conv2_2)

            # Convolutional Block 3
            conv3_1 = Conv2D(128, (3, 3), activation='relu', padding='same')(pool2)
            conv3_2 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv3_1)
            pool3 = MaxPooling2D(pool_size=(2, 2))(conv3_2)

            # PolyNet Block
            poly_block = Conv2D(256, (3, 3), activation='relu', padding='same')(pool3)
            poly_block = Conv2D(256, (3, 3), activation='relu', padding='same')(poly_block)
            poly_block = Conv2D(256, (3, 3), activation='relu', padding='same')(poly_block)

            # Merge Block
            merged = concatenate([pool3, poly_block], axis=-1)

            # Classifier
            gap = GlobalAveragePooling2D()(merged)
            dense1 = Dense(512, activation='relu')(gap)
            dropout = Dropout(0.5)(dense1)
            ff = Flatten()(dropout)
            outputs = Dense(num_classes, activation='softmax')(ff)
            # outputs = Dense(num_classes, activation='softmax')(dropout)

            model = Model(inputs=inputs, outputs=outputs)
            return model

        X_trainn = np.resize(X_train, (X_train.shape[0], 224, 224, 3))
        X_restt = np.resize(X_test, (X_test.shape[0], 224, 224, 3))
        ep = 1
        ln = len(Y_train[1])
        model = PolyNet(num_classes=ln)
        model.compile(optimizer='Adam', loss='categorical_crossentropy',
                      metrics=['accuracy'])
        if ep == '100': model.fit(X_trainn, Y_train, batch_size=32, epochs=ep)
        model.fit(X_trainn, Y_train, batch_size=32, epochs=ep, verbose=0)
        # test_images = np.random.rand(10, 224, 224, 3)
        y_pred = model.predict(X_restt)
        # predictions = array(predictions, axis=[1, 1])
        y_pred = arraY(y_pred,  axis=4)
        return Confusion_matrix.confu_matrix(Y_test, y_pred), y_pred

    def reshape_(data):
            # Convert the data to the appropriate data type (e.g., uint8)
            data_uint8 = (data * 255).astype(np.uint8)
            # Reshape and resize the data
            resized_data = np.zeros((len(data), 32, 32, 1), dtype=np.uint8)
            for i in range(len(data_uint8)):
                img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
                img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
                img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 1, axis=2)  # Convert to 3 channels
                resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
            return resized_data

    def LeNet_():
        from tensorflow.keras import layers, models
        print("\n LeNet Model")
        x_train = reshape_(X_train)
        x_test = reshape_(X_test)
        input_shape_ = (32, 32, 1)
        y_train = Y_train#to_categorical(Y_train)
        y_test = Y_test#to_categorical(Y_test)
        # Build the LeNet-5 model
        model = models.Sequential()
        ln = len(y_train[1])

        # define the first set of CONV => ACTIVATION => POOL layers
        model.add(layers.Conv2D(6, (5, 5), activation='relu', input_shape=input_shape_))
        model.add(layers.MaxPooling2D((2, 2)))

        # define the second set of CONV => ACTIVATION => POOL layers
        model.add(layers.Conv2D(16, (5, 5), activation='relu'))
        model.add(layers.MaxPooling2D((2, 2)))

        # define the first FC => ACTIVATION layers
        model.add(layers.Flatten())
        model.add(layers.Dense(120, activation='relu'))
        model.add(layers.Dense(84, activation='relu'))
        # define the second FC layer
        model.add(layers.Dense(ln, activation='softmax'))

        # Compile the model
        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])

        # Train the model
        model.fit(x_train, y_train, epochs=1, batch_size=64, validation_split=0.2, verbose=0)
        y_pred = model.predict(x_test)
        y_pred = arraY(y_pred.argmax(axis=-1), axis=5)
        return Confusion_matrix.confu_matrix(Y_test.reshape(-1, 1), y_pred), y_pred

    def prop_():
        from Mod_Linknet import linknet
        pred = arraY(linknet(X_train, X_test, Y_train, Y_test), axis=1)
        return Confusion_matrix.confu_matrix(Y_test, pred), pred

    run = False
    if run:

        print('###~~~~~~~Level Classification~~~~~~###')
        learn_percent, learning_percentage = [0.6, 0.7, 0.8, 0.9], ['60', '70', '80', '90']
        for lp, lpstr in zip(learn_percent, learning_percentage):
            feat = np.load('FEAT.npy', allow_pickle=True)
            label = np.load('label.npy', allow_pickle=True)
            c0 = np.where(label == 0)[0]
            c1 = np.where(label == 1)[0]
            f1 = feat[c0]
            f2 = feat[c1]
            l1 = label[c0]
            l2 = label[c1]
            fet = np.concatenate((f1, f2[0: 765]), axis=0)
            lab = np.concatenate((l1, l2[0: 765]), axis=0)
            ln = len(set(lab))
            np.save('pre_evaluated/tp', lp)
            featt = fet / np.max(fet)
            X_train, X_test, Y_train, Y_test = train_test_split(featt, lab.reshape(-1, 1), train_size=lp,
                                                                random_state=0)
            np.save('pre_evaluated/Y_test', Y_test)
            classifier = (ar([prop_(), Bspr1(), Bspr2(), PloyNet_Classify(), Bi_GRU(),
                              ghostnet_(X_train, X_test, Y_train, Y_test),
                              alexnet_(X_train, X_test, Y_train, Y_test), LeNet_()]))
            result_ = ar([classifier[i][0] for i in range(len(classifier))])
            pred = np.array([classifier[i][1] for i in range(len(classifier))])
            np.save(f'pre_evaluated/pred_label{lpstr}', pred)
            np.save(f'pre_evaluated/act_label{lpstr}', Y_test)
            clmn = ['Proposed', 'Base1', 'Base2', 'PolyNet', 'Bi-GRU', 'Ghostnet', 'Alexnet', 'Lenet']
            indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR', 'FDR', 'FOR']
            globals()['df' + lpstr] = pd.DataFrame(result_.transpose(), columns=clmn, index=indx)

        key = ['60', '70', '80', '90']
        frames = [df60, df70, df80, df90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/Classifier.csv')

        print('# ------Statistical Analysis--------#')

        feat = np.load('FEAT.npy', allow_pickle=True)
        label = np.load('label.npy', allow_pickle=True)
        c0 = np.where(label == 0)[0]
        c1 = np.where(label == 1)[0]
        f1 = feat[c0]
        f2 = feat[c1]
        l1 = label[c0]
        l2 = label[c1]
        fet = np.concatenate((f1, f2[0: 765]), axis=0)
        lab = np.concatenate((l1, l2[0: 765]), axis=0)
        ln = len(set(lab))
        true_lab, pred_label = [], []
        lp = 0.8
        for loop in range(10):
            featt = fet / np.max(fet)
            X_train, X_test, Y_train, Y_test, = train_test_split(featt, lab, stratify=lab, train_size=lp,
                                                                 random_state=0)
            np.save('pre_evaluated/Y_test', Y_test);
            true_lab.append(Y_test);
            np.save('pre_evaluated/tp', lp)
            result = (ar([prop_(), Bspr1(), Bspr2(), PloyNet_Classify(), Bi_GRU(),
                              ghostnet_(X_train, X_test, Y_train, Y_test),
                              alexnet_(X_train, X_test, Y_train, Y_test), LeNet_()]))
            perf = ar([result[i][0] for i in range(len(result))])
            clmn = ['Proposed', 'Base1', 'Base2', 'PolyNet', 'Bi-GRU', 'Ghostnet', 'Alexnet', 'Lenet']
            indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR', 'FDR', 'FOR']
            globals()['df_' + f'{loop}'] = pd.DataFrame(perf.transpose(), columns=clmn, index=indx)

        key = np.arange(10).tolist()
        frames = [df_0, df_1, df_2, df_3, df_4, df_5, df_6, df_7, df_8, df_9]
        df = pd.concat(frames, keys=key, axis=0)
        df.to_csv(f'pre_evaluated/StatisticalComparision.csv')

        ablation = ab_comp()

    def line_graph(X, clr=None, index=None, xlabel=None, ylabel=None, case=None):
        plt.style.use('grayscale')
        plt.figure(figsize=(9.5, 6))
        plt.rc('font', weight='bold')
        markers = ['p', '^', 'o', 'd', '>', 'h', 's', '<']
        # clrs = ['blue', 'orange', 'gray', 'purple', 'r', 'olive', 'yellow', 'tomato']
        # clrs = ['blue', 'tab:brown', 'gray', 'tab:orange', 'r', 'springgreen', 'yellow', 'deeppink']
        for i in range(X.shape[1]):
            plt.plot(X[:, i], color=clr[i], linestyle='solid', linewidth=3,
                     marker=markers[i], markersize=15, label=index[i])  # markerfacecolor=clrs[i],
        plt.xlabel(xlabel, fontname='Times New Roman', weight='bold', size=18)
        plt.ylabel(ylabel, fontname='Times New Roman', weight='bold', size=18)
        plt.xticks([r for r in range(4)],
                   ['60', '70', '80', '90'])
        # plt.grid(color='r', linestyle=':', linewidth=0.5)
        plt.subplots_adjust(bottom=0.25)
        plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), fontsize=12, ncol=4,
                   frameon=True, framealpha=1, edgecolor='k', fancybox=True)
        plt.xticks(size=14, weight='bold')
        plt.yticks(size=14, weight='bold')
        # plt.grid(True, which='major', axis='both', linestyle='-', linewidth=0.75, zorder=0)
        # plt.grid(True, which='minor', axis='both', linestyle=':', linewidth=0.5, zorder=0)
        for spine in plt.gca().spines.values():
            spine.set_linewidth(3)
        # Enable minor ticks
        plt.minorticks_on()
        plt.savefig(f'Result/version1/{ylabel}.png')
        plt.savefig(f'Result/version2/{ylabel}.png')


    print('\t\t\t\t\t', Fore.LIGHTYELLOW_EX + 'Results')
    print('\t\t\t\t\t', Fore.LIGHTYELLOW_EX + '*******')

    column = ['TL-ELN', 'AD-Graph', 'BiMT', 'PolyNet', 'Bi-GRU', 'Ghostnet', 'Alexnet', 'Lenet']
    plot_result = pd.read_csv(f'pre_evaluated/saved/Classifier.csv', index_col=[0, 1])
    plot_result.columns = column

    key = np.arange(10).tolist()
    df_stat = pd.read_csv(f'pre_evaluated/saved/StatisticalComparision.csv', index_col=[0, 1])
    stat = df_stat.loc[(key, ['Accuracy']), :].values
    stat = stat_analysis(stat).transpose()
    df_ = pd.DataFrame(stat, ['Mean', 'Median', 'Std-Dev', 'Min', 'Max'],
                       ['TL-ELN', 'AD-Graph', 'BiMT', 'PolyNet', 'Bi-GRU', 'Ghostnet', 'Alexnet', 'Lenet'])
    df_.to_csv(f'pre_evaluated/statistical analysis.csv')

    print('\n\t\t\t\t\t', Fore.LIGHTRED_EX + 'Statistical Feature-Accuracy ')
    print('\t\t\t\t\t', Fore.LIGHTRED_EX + '******************* ')
    df_.to_csv(f'Result/version1/statistical analysis_Accuracy.csv')
    df_.to_csv(f'Result/version2/statistical analysis_Accuracy.csv')
    print(df_.to_markdown())

    print('\n\t\t\t\t\t', Fore.LIGHTGREEN_EX + 'Ablation Analysis-80% ')
    print('\t\t\t\t\t', Fore.LIGHTGREEN_EX + '***************** ')
    ab = pd.read_csv(f'pre_evaluated/saved/ablation.csv', index_col=[0])
    # ab.to_csv(f'Result/version1/Ablation_80%.csv')
    # ab.to_csv(f'Result/version2/Ablation_80%.csv')
    print(ab.to_markdown())

    print('\n\t\t\t\t\t', Fore.LIGHTGREEN_EX + 'Segmentation Comparision')
    print('\t\t\t\t\t', Fore.LIGHTGREEN_EX + '************************ ')
    seg = pd.read_csv(f'pre_evaluated/saved/Segmentation.csv', index_col=[0])
    # seg.to_csv(f'Result/version1/segmentation_result.csv')
    # seg.to_csv(f'Result/version2/segmentation_result.csv')
    print(seg.to_markdown())

    print('\n\t\t\t\t\t', Fore.LIGHTGREEN_EX + 'K-Fold Comparision')
    print('\t\t\t\t\t', Fore.LIGHTGREEN_EX + '******************* ')
    seg = pd.read_csv(f'pre_evaluated/saved/kfold.csv', index_col=[0])
    # seg.to_csv(f'Result/version1/kfold.csv')
    # seg.to_csv(f'Result/version2/kfold.csv')
    print(seg.to_markdown())

    indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR', 'FDR', 'FOR']

    for i in range(60, 91, 10):
        avg = plot_result.loc[i, :]
        avg.reset_index(drop=True, level=0)
        avg.to_csv(f'Result/' + str(i) + '.csv')
        print('\n\t', Fore.MAGENTA + str(i))
        print(avg.to_markdown())

    # Analysis plot
    for idx, jj in enumerate(indx):
        colors = ['deeppink', 'c', 'crimson', 'tab:olive', 'navy', 'tab:pink', 'olivedrab', 'darkgreen'] #        colors = ['deeppink', 'goldenrod', 'tab:brown', 'mediumpurple', 'c', 'r', 'springgreen', 'tab:orange']
        new_ = plot_result.loc[([60, 70, 80, 90], [jj]), :]
        new_.reset_index(drop=True, level=1, inplace=True)
        new = new_.values
        line_graph(new, clr=colors, index=column, xlabel='Training Data(%)',
                   ylabel=indx[idx])
    plt.show()


init(autoreset=True)
popup.popup(full_analysis, result.result)

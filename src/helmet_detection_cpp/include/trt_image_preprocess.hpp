/*
 * @Description: 仿射变换头文件 - 用于图像预处理和坐标变换
 * 基于0408_deploy_wly项目的实现
 */
#ifndef TRT_IMAGE_PREPROCESS_HPP
#define TRT_IMAGE_PREPROCESS_HPP

#include "cuda_runtime_api.h"
#include <opencv2/opencv.hpp>

namespace helmet_detection {
    namespace ImagePreProcess {

        /**
         * @brief 存储等比例缩放前后的图像的宽高数据
         */
        struct TransInfo {
            int src_w = 0; // 缩放前图像宽
            int src_h = 0; // 缩放前图像高
            int tar_w = 0; // 缩放后图像宽
            int tar_h = 0; // 缩放后图像高
            TransInfo() = default;
            TransInfo(int src_width, int src_height, int tar_width, int tar_height)
                : src_w(src_width), src_h(src_height), tar_w(tar_width), tar_h(tar_height) {}
        };

        /**
         * @brief 仿射变换矩阵，用于坐标转换
         */
        struct AffineMatrix {
            float forward[6];    // 从原图到目标图像的变换（包含缩放和居中偏移）
            float reverse[6];    // 从目标图像回原图的变换（用于后处理坐标映射）
            float forward_scale; // 当前尺寸转为目标尺寸的缩放系数
            float reverse_scale; // 目标尺寸转为当前尺寸的缩放系数

            /**
             * @brief 计算从原图到目标图像的变换矩阵
             * @param trans 缩放图像的原始尺寸和变换后的尺寸数据
             */
            void calcForwardMatrix(TransInfo trans) {
                forward[0] = forward_scale; // x方向缩放系数
                forward[1] = 0;
                forward[2] = -forward_scale * trans.src_w * 0.5 + trans.tar_w * 0.5; // x方向偏移（居中）
                forward[3] = 0;
                forward[4] = forward_scale; // y方向缩放系数
                forward[5] = -forward_scale * trans.src_h * 0.5 + trans.tar_h * 0.5; // y方向偏移（居中）
            }

            /**
             * @brief 计算从目标图像回原图的变换矩阵
             * @param trans 缩放图像的原始尺寸和变换后的尺寸数据
             */
            void calcReverseMatrix(TransInfo trans) {
                reverse[0] = reverse_scale; // x方向反向缩放系数
                reverse[1] = 0;
                reverse[2] = -reverse_scale * trans.tar_w * 0.5 + trans.src_w * 0.5; // x方向反向偏移
                reverse[3] = 0;
                reverse[4] = reverse_scale; // y方向反向缩放系数
                reverse[5] = -reverse_scale * trans.tar_h * 0.5 + trans.src_h * 0.5; // y方向反向偏移
            }

            /**
             * @brief 初始化仿射变换矩阵
             * @param trans 缩放图像的原始尺寸和变换后的尺寸数据
             */
            void init(TransInfo trans) {
                // 计算宽度和高度的缩放比例
                float scaled_w = static_cast<float>(trans.tar_w) / trans.src_w;
                float scaled_h = static_cast<float>(trans.tar_h) / trans.src_h;

                // 选择较小的缩放比例，确保图像能完整放入目标尺寸（等比例缩放）
                forward_scale = (scaled_w < scaled_h) ? scaled_w : scaled_h;
                reverse_scale = 1.0f / forward_scale; // 反向缩放系数

                // 计算正向和反向变换矩阵
                calcForwardMatrix(trans);
                calcReverseMatrix(trans);
            }
        };

        /**
         * @brief 利用仿射变换矩阵，对像素坐标进行变换
         * @param trans_matrix 仿射变换矩阵
         * @param src_x 原始图像上的x坐标
         * @param src_y 原始图像上的y坐标
         * @param tar_x 输出：变换后的x坐标
         * @param tar_y 输出：变换后的y坐标
         */
        inline __host__ __device__ void affineTransformation(
            float trans_matrix[6],
            int src_x, int src_y,
            float* tar_x, float* tar_y) {
            *tar_x = trans_matrix[0] * src_x + trans_matrix[1] * src_y + trans_matrix[2];
            *tar_y = trans_matrix[3] * src_x + trans_matrix[4] * src_y + trans_matrix[5];
        }

        /**
         * @brief GPU加速的预处理函数（等比例缩放、BGR转RGB、归一化）
         * @param h_src 在CPU上的原始图像数据
         * @param d_tar 在GPU上的目标数据
         * @param tar_h 目标图像的高度
         * @param tar_w 目标图像的宽度
         * @param trans 变换前后图像的宽高数据
         * @param affine_matrix 仿射变换矩阵
         */
        void keepRatioResizeBGR2RGBNormalizeGpu(
            const cv::Mat& h_src,
            float* d_tar,
            const int& tar_h,
            const int& tar_w,
            TransInfo& trans,
            AffineMatrix& affine_matrix);

    } // namespace ImagePreProcess

} // namespace helmet_detection

#endif // TRT_IMAGE_PREPROCESS_HPP
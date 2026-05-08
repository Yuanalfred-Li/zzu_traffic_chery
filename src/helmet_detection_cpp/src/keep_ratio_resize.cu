/*
 * @Description: CUDA加速的图像预处理内核
 * 基于0408_deploy_wly项目的实现
 * 功能：等比例缩放、BGR转RGB、归一化、双线性插值
 */

#include "trt_image_preprocess.hpp"
#include <cuda_runtime.h>
#include <iostream>

namespace helmet_detection {
    namespace ImagePreProcess {

        /**
         * @brief CUDA内核：使用双线性插值进行图像缩放、BGR转RGB、归一化
         * @param tar 目标图像数据（NCHW格式）
         * @param src 原始图像数据（HWC格式）
         * @param trans 变换前后图像的宽高数据
         * @param affine_matrix 仿射变换矩阵
         */
        __global__ void warpaffineBGR2RGBNormalizeKernel(
            float* tar, uint8_t* src,
            TransInfo trans, AffineMatrix affine_matrix) {

            // 计算目标图像上的像素坐标
            int x = blockIdx.x * blockDim.x + threadIdx.x;
            int y = blockIdx.y * blockDim.y + threadIdx.y;

            // 边界检查
            if (x >= trans.tar_w || y >= trans.tar_h) {
                return;
            }

            // 使用反向变换，从目标图像坐标系转换到源图像坐标系
            float src_x, src_y;
            affineTransformation(affine_matrix.reverse, x + 0.5f, y + 0.5f, &src_x, &src_y);

            // 计算源图像上对应的4个像素坐标（双线性插值）
            int src_x1 = static_cast<int>(floor(src_x - 0.5f));   // 左上角x
            int src_y1 = static_cast<int>(floor(src_y - 0.5f));   // 左上角y
            int src_x2 = src_x1 + 1;                             // 右下角x
            int src_y2 = src_y1 + 1;                             // 右下角y

            // 确保不会越界
            if (src_y1 < 0 || src_x1 < 0 || src_y1 >= trans.src_h || src_x1 >= trans.src_w) {
                // 越界时填充114（letterbox填充值，归一化后）
                float pad_value = 114.0f / 255.0f;
                int tar_idx = y * trans.tar_w + x;
                int tar_area = trans.tar_w * trans.tar_h;
                tar[tar_idx + tar_area * 0] = pad_value; // R
                tar[tar_idx + tar_area * 1] = pad_value; // G
                tar[tar_idx + tar_area * 2] = pad_value; // B
            } else {
                // 双线性插值
                float tw = src_x - src_x1 - 0.5f;  // x方向偏移（相对于左上角）
                float th = src_y - src_y1 - 0.5f;  // y方向偏移（相对于左上角）

                // 计算4个区域的权重
                float a1_1 = (1.0f - tw) * (1.0f - th);  // 左上
                float a1_2 = tw * (1.0f - th);            // 右上
                float a2_1 = (1.0f - tw) * th;            // 左下
                float a2_2 = tw * th;                     // 右下

                // 获取4个像素的起始索引
                int src_idx1_1 = (src_y1 * trans.src_w + src_x1) * 3;   // 左上
                int src_idx1_2 = (src_y1 * trans.src_w + src_x2) * 3;   // 右上
                int src_idx2_1 = (src_y2 * trans.src_w + src_x1) * 3;   // 左下
                int src_idx2_2 = (src_y2 * trans.src_w + src_x2) * 3;   // 右下

                // 目标图像像素索引
                int tar_idx = y * trans.tar_w + x;
                int tar_area = trans.tar_w * trans.tar_h;

                // BGR转RGB + 归一化 + 双线性插值
                // R通道（原本的B通道）
                tar[tar_idx + tar_area * 0] = (
                    a1_1 * src[src_idx1_1 + 2] +
                    a1_2 * src[src_idx1_2 + 2] +
                    a2_1 * src[src_idx2_1 + 2] +
                    a2_2 * src[src_idx2_2 + 2]
                ) / 255.0f;

                // G通道（原本的G通道）
                tar[tar_idx + tar_area * 1] = (
                    a1_1 * src[src_idx1_1 + 1] +
                    a1_2 * src[src_idx1_2 + 1] +
                    a2_1 * src[src_idx2_1 + 1] +
                    a2_2 * src[src_idx2_2 + 1]
                ) / 255.0f;

                // B通道（原本的R通道）
                tar[tar_idx + tar_area * 2] = (
                    a1_1 * src[src_idx1_1 + 0] +
                    a1_2 * src[src_idx1_2 + 0] +
                    a2_1 * src[src_idx2_1 + 0] +
                    a2_2 * src[src_idx2_2 + 0]
                ) / 255.0f;
            }
        }

        /**
         * @brief 启动CUDA内核进行预处理
         */
        void keepRatioResizeBGR2RGBNormalizeGpu(
            const cv::Mat& h_src,
            float* d_tar,
            const int& tar_h,
            const int& tar_w,
            TransInfo& trans,
            AffineMatrix& affine_matrix) {

            // 在GPU上分配源图像内存
            uint8_t* d_src = nullptr;
            int height = h_src.rows;
            int width = h_src.cols;
            int channels = h_src.channels();
            int src_size = height * width * channels * sizeof(uint8_t);

            cudaError_t err = cudaMalloc(&d_src, src_size);
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error (cudaMalloc): " << cudaGetErrorString(err) << std::endl;
                exit(1);
            }

            // 将源图像数据拷贝到GPU
            err = cudaMemcpy(d_src, h_src.data, src_size, cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error (cudaMemcpy): " << cudaGetErrorString(err) << std::endl;
                exit(1);
            }

            // 设置CUDA内核参数
            dim3 dim_block(32, 32);  // 每个block 32x32线程
            dim3 dim_grid(
                (tar_w + dim_block.x - 1) / dim_block.x,
                (tar_h + dim_block.y - 1) / dim_block.y
            );

            // 启动CUDA内核
            warpaffineBGR2RGBNormalizeKernel<<<dim_grid, dim_block>>>(
                d_tar, d_src, trans, affine_matrix);

            // 同步GPU操作
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error (cudaDeviceSynchronize): " << cudaGetErrorString(err) << std::endl;
                exit(1);
            }

            // 释放GPU上的源图像内存
            err = cudaFree(d_src);
            if (err != cudaSuccess) {
                std::cerr << "CUDA Error (cudaFree): " << cudaGetErrorString(err) << std::endl;
                exit(1);
            }
        }

    } // namespace ImagePreProcess

} // namespace helmet_detection
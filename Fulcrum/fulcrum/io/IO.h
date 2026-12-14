#pragma once

#include <fstream>
#include <filesystem>
#include <fulcrum/Tensor.cuh>
#include <fulcrum/CPUTensor.h>
#include <fulcrum/nn/NN.h>
#include <iostream>

using namespace fulcrum::nn;

namespace fulcrum::io
{
	void save_vector_bin(const vector<float>& x, const filesystem::path& path);

	void load_vector_bin(vector<float>& x, const filesystem::path& path);

	void save_tensor(const Tensor& T, const filesystem::path& path);

	Tensor load_tensor(const filesystem::path& path);

	void save_model(const Parameters& params, const filesystem::path& path);

	Parameters load_model(const filesystem::path& path);

	void save_nn(const NN_model& model, const filesystem::path& path, bool save_adam = false);

	NN_model load_nn(const filesystem::path& path, bool restore_adam = false);

	void save_cnn(const CNN_model& model, const filesystem::path& path, bool save_adam = false);

	void save_cnn_image(
		const CPUTensor& X,
		int imgIdx,
		const std::filesystem::path& path);

	void save_dataset(const Dataset& data, const filesystem::path& path);

	CNN_model load_cnn(const filesystem::path& path, bool restore_adam = false);

	CPUTensor load_imgs(const cv::String& folder_path, bool resize = true, int size = 128);

	CPUTensor load_imgs(const vector<filesystem::path>& paths, bool resize = true, int size = 128);

	CPUTensor load_img(const cv::String& path, bool resize = true, int size = 128);

	CPUTensor loadMatrixBin(const std::string& filepath, int rows, int cols);

	CPUTensor loadTensorBin(const std::string& filepath, const std::vector<int>& shape);

	Dataset load_dataset(const filesystem::path& path);
}
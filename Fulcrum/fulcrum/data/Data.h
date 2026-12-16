#pragma once

#include <fulcrum/CPUTensor.h>
#include <fulcrum/Tensor.cuh>
#include <opencv2/core.hpp>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/cuda.hpp>
#include <fstream>

namespace fulcrum::nn
{
	struct CNN_model;
}

namespace fulcrum::data
{
	struct ImgPred
	{
		filesystem::path path;
		string label;
	};

	struct Dataset
	{
		CPUTensor samples;
		CPUTensor labels;
		vector<string> class_labels;

		Dataset(const CPUTensor& X, const CPUTensor& y): samples(X), labels(y) {}
	};

	struct DatasetSplits
	{
		Dataset train;
		Dataset test;
		Dataset val;

		DatasetSplits(const Dataset& train, const Dataset& test, const Dataset& val): train(train), test(test), val(val) {}
	};

	struct DataLoader
	{
		CPUTensor samples;
		CPUTensor labels;
		int batch_size;

		DataLoader(const Dataset& data, int batch_size = 32)
		{
			if (data.samples.dim() > 4 || data.samples.dim() < 2 || data.samples.dim() == 3)
				throw runtime_error("Dataset samples must be 4 dimensional!");

			if (data.labels.dim() != 2)
				throw runtime_error("Dataset labels must be 2 dimensional!");

			this->samples = data.samples;
			this->labels = data.labels;
			this->batch_size = batch_size;
		}

		DataLoader(const CPUTensor& X, const CPUTensor& y, int batch_size = 32)
		{
			if (X.dim() > 4 || X.dim() < 2 || X.dim() == 3)
				throw runtime_error("Samples dataset must be 4 or 2 dimensional!");

			if (y.dim() != 2)
				throw runtime_error("Labels dataset must be 2 dimensional!");

			this->samples = X;
			this->labels = y;
			this->batch_size = batch_size;
		}

		DataLoader(const CPUTensor& X, int batch_size = 32)
		{
			if (X.dim() > 4 || X.dim() < 2 || X.dim() == 3)
				throw runtime_error("Samples dataset must be 4 or 2 dimensional!");

			this->samples = X;
			this->batch_size = batch_size;
		}

		int size() const;

		int nr_samples() const;

		int nr_labels() const;

		struct Batch
		{
			CPUTensor sample;
			CPUTensor label;
		};

		Batch operator[](int index);

		const Batch operator[](int index) const;

		struct Iterator
		{
			int position;
			DataLoader* owner;

			Batch operator*() const
			{
				return (*owner)[position];
			}

			void operator++()
			{
				++position;
			}

			bool operator!=(const Iterator& other) const
			{
				return this->position != other.position;
			}
		};

		Iterator begin() { return { 0, this }; }
		Iterator end() { return { size(), this }; }

		//const Iterator begin() { return { 0, this }; };
		//const Iterator end() { return { size(), this }; };
	};

	struct BrightnessTransform
	{
		float percentage = 0.0f;
		float min_val = 0.0f;
		float max_val = 0.0f;
	};

	struct ContrastTransform
	{
		float percentage = 0.0f;
		float pivot = 0.0f;
		float min_val = 0.0f;
		float max_val = 0.0f;
	};

	struct NoiseTransform
	{
		float percentage = 0.0f;
		float min_val = 0.0f;
		float max_val = 0.0f;
	};
	struct GainTransform
	{
		float percentage = 0.0f;
		float min_val = 0.0f;
		float max_val = 0.0f;
	};

	struct RotationTransform
	{
		float percentage = 0.0f;
		float min_degrees = 0.0f;
		float max_degrees = 0.0f;
	};

	struct ZoomTransform
	{
		float percentage = 0.0f;
		float min_scale = 1.0f;
		float max_scale = 1.0f;
	};

	struct ShiftTransform
	{
		float percentage = 0.0f;
		float min_fraction = 0.0f;
		float max_fraction = 0.0f;
	};

	struct AugmentConfig
	{
		BrightnessTransform brightness;
		ContrastTransform contrast;
		NoiseTransform noise;
		GainTransform gain;
		RotationTransform rotation;
		ZoomTransform zoom;
		ShiftTransform shift;
	};

	void printMnistImage(const CPUTensor& img, int sample_idx);

	float choose_label(const Tensor& y, int idx);

	CPUTensor choose_img(const CPUTensor& X, int idx);

	Dataset make_dataset(const cv::String& path, const vector<string>& classes, bool resize = true, int size = 128);

	DatasetSplits train_test_val_split(const Dataset& dataset, float test = 0.1f, float val = 0.2f, bool shuffle = true, int seed = 42);

	DatasetSplits make_and_split(const cv::String& path, const vector<string>& classes, bool resize = true, int size = 128);

	vector<string> labels_from_indices(const CPUTensor& indices, const vector<string>& classes);

	vector<filesystem::path> sorted_paths(const filesystem::path& path);

	vector<ImgPred> load_and_predict_with_labels(const fulcrum::nn::CNN_model& model, const filesystem::path& path, const vector<string>& classes, bool type = 0, int batch_size = 32, bool resize = true, int size = 128);

	CPUTensor create_mask(const CPUTensor& rand, float probability);

	CPUTensor& warp_image(CPUTensor& image, int img_index, float degrees, float scale, float x_fraction, float y_fraction);

	Tensor& augment(Tensor& images, const AugmentConfig& config);
}
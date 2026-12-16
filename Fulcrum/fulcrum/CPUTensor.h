#pragma once

#include <vector>
#include <fulcrum/shared/Common.h>
#include <string>
#include <numbers>

using namespace std;

namespace fulcrum
{
	struct CPUStorage
	{
		vector<float> f;
		vector<int32_t> i;
	};

	class CPUTensor
	{
	private:
		CPUStorage data;
		vector<int> shape;
		vector<int> stride;
		int total = 0;
		DataType dtype = DataType::float32;

		static int calculateTotal(const vector<int>& shape);
		static vector<int> calculateStride(const vector<int>& shape);
		template<typename T>
		void recursivePrint(const vector<T>& vals, int dim, int offset, int indent) const;

	public:
		CPUTensor();

		CPUTensor(const vector<int>& shape, DataType dtype = DataType::float32);

		float& operator()(int index);

		const float& operator()(int index) const;

		float* getFloatData();

		const float* getFloatData() const;

		const std::vector<float>& getFloatVector() const;

		int* getIntData();

		const int* getIntData() const;

		CPUTensor& operator=(const vector<float>& X);

		CPUTensor& operator=(const vector<int32_t>& X);

		int size() const;

		int dim() const;

		static CPUTensor zeros(const vector<int>& shape, const DataType& dtype = DataType::float32);

		CPUTensor& resize(const vector<int>& shape);

		const vector<int>& getShape() const;

		const vector<int>& getStride() const;

		DataType getDataType() const;

		Tensor toCUDA() const;

		void print() const;

		void print_dims() const;

		static void setSeed(int seed);

		static CPUTensor random(const vector<int>& shape);

		static CPUTensor randomUniform(const vector<int>& shape, float start, float end);

		static void recursMapping(vector<int>& I, const vector<int>& shape, const vector<int>& stride, int idx, int dim);

		//static CPUTensor theMax(const CPUTensor& A, int axis);

		static CPUTensor inverse_matrix(const CPUTensor& M);
	};

	CPUTensor createRotationMatrix_inverse(const CPUTensor& center, float x_shift, float y_shift, float scale, float degrees);
}
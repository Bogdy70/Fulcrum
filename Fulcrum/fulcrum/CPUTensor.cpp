#include <fulcrum/CPUTensor.h>
#include <fulcrum/Tensor.cuh>
#include <stdexcept>
#include <iostream>
#include <random>
#include <fstream>

static random_device rd;
static mt19937 gen(rd());

namespace fulcrum
{
	CPUTensor::CPUTensor() : data(), shape(), stride(), total(0), dtype(DataType::float32) {}

	int CPUTensor::calculateTotal(const vector<int>& shape)
	{
		int res = 1;

		for (int i = 0; i < static_cast<int>(shape.size()); i++)
		{
			if (shape[i] <= 0)
				throw runtime_error("Tensor dimension cannot be less than or 0.");
			res *= shape[i];
		}

		return res;
	}

	vector<int> CPUTensor::calculateStride(const vector<int>& shape)
	{
		vector<int> res(shape.size());

		int val = 1;
		for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--)
		{
			res[i] = val;
			val *= shape[i];
		}

		return res;
	}

	template<typename T>
	void CPUTensor::recursivePrint(const vector<T>& vals, int dim, int offset, int indent) const
	{
		int rank = static_cast<int>(shape.size());

		if (rank == 0)
		{
			cout << vals[0];
			return;
		}

		if (dim == rank - 1)
		{
			cout << "[";
			for (int i = 0; i < shape[dim]; i++)
			{
				cout << vals[offset + i * stride[dim]];

				if (i != shape[dim] - 1)
					cout << ", ";
			}
			cout << "]";
			return;
		}

		cout << "[";
		for (int i = 0; i < shape[dim]; i++)
		{
			int new_offset = offset + i * stride[dim];

			if (i > 0)
			{
				cout << ",\n";
				cout << string(indent + 1, ' ');
			}

			recursivePrint(vals, dim + 1, new_offset, indent + 1);
		}
		cout << "]";
	}

	CPUTensor::CPUTensor(const vector<int>& shape, DataType dtype) : data(), shape(shape), stride(calculateStride(shape)), total(0), dtype(dtype)
	{
		total = calculateTotal(shape);
		switch (dtype)
		{
		case DataType::float32:
			data.f = vector<float>(total);
			break;
		case DataType::int32:
			data.i = vector<int32_t>(total);
			break;
		default:
			throw runtime_error("Invalid data type!");
		}
	}

	float& CPUTensor::operator()(int index)
	{
		return data.f.at(index);
	}

	const float& CPUTensor::operator()(int index) const
	{
		return data.f.at(index);
	}

	float* CPUTensor::getFloatData()
	{
		if (dtype != DataType::float32)
			throw runtime_error("Data type must be float!");

		return data.f.data();
	}

	const float* CPUTensor::getFloatData() const
	{
		if (dtype != DataType::float32)
			throw runtime_error("Data type must be float!");

		return data.f.data();
	}

	const vector<float>& CPUTensor::getFloatVector() const
	{
		if (dtype != DataType::float32) {
			throw std::runtime_error("Data type must be float!");
		}

		return data.f;
	}

	int* CPUTensor::getIntData()
	{
		if (dtype != DataType::int32)
			throw runtime_error("Data type must be int!");

		return data.i.data();
	}
	const int* CPUTensor::getIntData() const
	{
		if (dtype != DataType::int32)
			throw runtime_error("Data type must be int!");

		return data.i.data();
	}

	CPUTensor& CPUTensor::operator=(const vector<float>& X)
	{
		if (dtype != DataType::float32)
			throw runtime_error("Data type must be float32!");

		if (X.size() != total)
			throw runtime_error("Sizes dont match!");
		data.f = X;

		return *this;
	}

	CPUTensor& CPUTensor::operator=(const vector<int32_t>& X)
	{
		if (dtype != DataType::int32)
			throw runtime_error("Data type must be int32!");

		if (X.size() != total)
			throw runtime_error("Sizes dont match!");
		data.i = X;

		return *this;
	}

	int CPUTensor::size() const
	{
		return total;
	}

	int CPUTensor::dim() const
	{
		return static_cast<int>(shape.size());
	}

	CPUTensor CPUTensor::zeros(const vector<int>& shape, const DataType& dtype)
	{
		CPUTensor T(shape, dtype);
		for (int i = 0; i < T.size(); i++)
			T(i) = 0.0f;
		return T;
	}

	CPUTensor& CPUTensor::resize(const vector<int>& shape)
	{
		if (dtype != DataType::float32)
			throw runtime_error("Data type must be float32!");

		CPUTensor X = zeros(shape, dtype);

		int copySize = total <= X.total ? total : X.total;

		for (int i = 0; i < copySize; i++)
			X(i) = data.f[i];

		*this = move(X);

		return *this;
	}

	const vector<int>& CPUTensor::getShape() const
	{
		return shape;
	}

	const vector<int>& CPUTensor::getStride() const
	{
		return stride;
	}

	DataType CPUTensor::getDataType() const
	{
		return dtype;
	}

	Tensor CPUTensor::toCUDA() const
	{
		Tensor T(shape, dtype);

		switch (dtype)
		{
		case DataType::float32:
			cudaMemcpy(T.getFloatData(), getFloatData(), T.byteSize(), cudaMemcpyHostToDevice);
			break;
		case DataType::int32:
			cudaMemcpy(T.getIntData(), getIntData(), T.byteSize(), cudaMemcpyHostToDevice);
			break;
		default:
			throw runtime_error("Invalid data type!");
		}

		return T;
	}

	void CPUTensor::print() const
	{
		switch (dtype)
		{
		case DataType::float32:
			recursivePrint(data.f, 0, 0, 0);
			break;
		case DataType::int32:
			recursivePrint(data.i, 0, 0, 0);
			break;
		default:
			throw runtime_error("invalid data type!");
		}

		cout << "\n";
	}

	void CPUTensor::print_dims() const
	{
		cout << "\n(";
		for (int i = 0; i < dim(); i++)
		{
			cout << shape[i];
			if (i != dim() - 1)
				cout << ", ";
		}
		cout << ")";
	}

	void CPUTensor::setSeed(int seed)
	{
		gen.seed(seed);
	}

	CPUTensor CPUTensor::random(const vector<int>& shape)
	{
		normal_distribution<float> dist(0.0f, 1.0f);

		CPUTensor T(shape);

		for (int i = 0; i < T.size(); i++)
			T(i) = dist(gen);

		return T;
	}

	CPUTensor CPUTensor::randomUniform(const vector<int>& shape, float start, float end)
	{
		uniform_real_distribution<float> dist(start, end);

		CPUTensor T(shape);

		for (int i = 0; i < T.size(); i++)
			T(i) = dist(gen);

		return T;
	}

	void CPUTensor::recursMapping(vector<int>& I, const vector<int>& shape, const vector<int>& stride, int idx, int dim)
	{
		int rank = shape.size();

		if (dim == rank)
		{
			I.push_back(idx);
			return;
		}

		for (int i = 0; i < shape[dim]; i++)
		{
			recursMapping(I, shape, stride, idx + i * stride[dim], dim + 1);
		}
	}

	/*CPUTensor CPUTensor::theMax(const CPUTensor& A, int axis)
	{
		vector<int> newShape = A.shape;
		vector<int> newStride = A.stride;
		vector<int> I;

		newShape.erase(newShape.begin() + axis);
		newStride.erase(newStride.begin() + axis);

		CPUTensor C(newShape);

		recursMapping(I, newShape, newStride, 0, 0);

		//C = vector<float>(I.begin(), I.end());

		int stride = A.stride[axis];

		for (int i = 0; i < C.total; i++)
		{
			float the_max = -FLT_MAX;
			int partial_idx = I[i];

			for (int k = 0; k < A.shape[axis]; k++)
			{
				if (A.rawData()[partial_idx + k * stride] > the_max)
					the_max = A.rawData()[partial_idx + k * stride];
			}

			C.rawData()[i] = the_max;
		}

		return C;
	}*/

	CPUTensor CPUTensor::inverse_matrix(const CPUTensor& M)
	{
		if (M.dim() != 2 || M.shape[0] != 2 || M.shape[1] != 2)
			throw runtime_error("Matrix must be a 2x2!");

		float det = (M(0) * M(3)) - (M(1) * M(2));

		if (!det)
			throw runtime_error("Matrix cannot have an inverse!");

		CPUTensor Inv(M.shape);

		Inv(0) = (1.0f / det) * M(3);
		Inv(1) = (-1.0f / det) * M(1);
		Inv(2) = (-1.0f / det) * M(2);
		Inv(3) = (1.0f / det) * M(0);

		return Inv;
	}

	CPUTensor createRotationMatrix_inverse(const CPUTensor& center, float x_shift, float y_shift, float scale, float degrees)
	{
		if (center.dim() != 2 || center.getShape()[0] != 1 || center.getShape()[1] != 2)
			throw runtime_error("Invalid center format!");

		float radians = degrees * (numbers::pi / 180.0f);

		float alpha = scale * cos(radians);
		float beta = scale * sin(radians);

		CPUTensor A({ 2, 2 });
		A = vector<float>{ alpha, beta, -beta, alpha };

		CPUTensor inverseA = CPUTensor::inverse_matrix(A);

		CPUTensor inverseAffine({ 2, 3 });

		float q0 = center(0) - (A(0) * center(0) + A(1) * center(1)) + x_shift;
		float q1 = center(1) - (A(2) * center(0) + A(3) * center(1)) + y_shift;

		inverseAffine(0) = inverseA(0);
		inverseAffine(1) = inverseA(1);
		inverseAffine(2) = -(inverseA(0) * q0 + inverseA(1) * q1);
		inverseAffine(3) = inverseA(2);
		inverseAffine(4) = inverseA(3);
		inverseAffine(5) = -(inverseA(2) * q0 + inverseA(3) * q1);

		return inverseAffine;
	}
}
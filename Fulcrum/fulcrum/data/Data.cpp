#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <nvtx3/nvToolsExt.h>
#include <fulcrum/data/Data.h>
#include <fulcrum/data/Data.h>
#include <iostream>
#include <filesystem>
#include <numeric>
#include <random>
#include <fulcrum/io/IO.h>

using namespace std;

namespace fulcrum::data
{
    int DataLoader::size() const
    {
        if (samples.dim() == 2)
            return ceil(static_cast<float>(samples.getShape()[1]) / batch_size);

        return ceil(static_cast<float>(samples.getShape()[0]) / batch_size);
    }

    int DataLoader::nr_samples() const
    {
        if (samples.dim() == 2)
            return samples.getShape()[1];

        return samples.getShape()[0];
    }

    int DataLoader::nr_labels() const
    {
        return labels.getShape()[1];
    }

    DataLoader::Batch DataLoader::operator[](int index)
    {
        DataLoader::Batch batch;

        int save_batch_size = index == size() - 1 && static_cast<float>(nr_samples()) / batch_size - index != 0 ? nr_samples() - (index * batch_size) : batch_size;

        if (samples.dim() == 2 && (labels.dim() == 2 || labels.size() == 0))
        {
            int features = samples.getShape()[0];

            batch.sample = CPUTensor({ features, save_batch_size });

            for (int f = 0; f < features; f++)
            {
                for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
                {
                    int other_idx = f * nr_samples() + b;
                    int save_idx = f * save_batch_size + (b - index * batch_size);

                    batch.sample(save_idx) = samples(other_idx);
                }
            }
        }
        else if (samples.dim() == 4 && (labels.dim() == 2 || labels.size() == 0))
        {
            int C = samples.getShape()[1];
            int H = samples.getShape()[2];
            int W = samples.getShape()[3];

            batch.sample = CPUTensor({ save_batch_size, C, H, W });

            for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
            {
                for (int c = 0; c < C; c++)
                {
                    for (int h = 0; h < H; h++)
                    {
                        for (int w = 0; w < W; w++)
                        {
                            int other_idx = b * C * H * W + c * H * W + h * W + w;
                            int save_idx = (b - index * batch_size) * C * H * W + c * H * W + h * W + w;

                            batch.sample(save_idx) = samples(other_idx);
                        }
                    }
                }
            }
        }
        else
            throw runtime_error("Invalid dataloader samples or labels dimensions!");

        if (labels.size())
        {
            int classes = labels.getShape()[0];

            batch.label = CPUTensor({ classes, save_batch_size });

            for (int cl = 0; cl < classes; cl++)
            {
                for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
                {
                    int other_idx = cl * nr_labels() + b;
                    int save_idx = cl * save_batch_size + (b - index * batch_size);

                    batch.label(save_idx) = labels(other_idx);
                }
            }
        }
        
        return batch;
    }

    const DataLoader::Batch DataLoader::operator[](int index) const
    {
        DataLoader::Batch batch;

        int save_batch_size = index == size() - 1 && static_cast<float>(nr_samples()) / batch_size - index != 0 ? nr_samples() - (index * batch_size) : batch_size;

        if (samples.dim() == 2 && labels.dim() == 2)
        {
            int features = samples.getShape()[0];

            batch.sample = CPUTensor({ features, save_batch_size });

            for (int f = 0; f < features; f++)
            {
                for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
                {
                    int other_idx = f * nr_samples() + b;
                    int save_idx = f * save_batch_size + (b - index * batch_size);

                    batch.sample(save_idx) = samples(other_idx);
                }
            }
        }
        else if (samples.dim() == 4 && labels.dim() == 2)
        {
            int C = samples.getShape()[1];
            int H = samples.getShape()[2];
            int W = samples.getShape()[3];

            batch.sample = CPUTensor({ save_batch_size, C, H, W });

            for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
            {
                for (int c = 0; c < C; c++)
                {
                    for (int h = 0; h < H; h++)
                    {
                        for (int w = 0; w < W; w++)
                        {
                            int other_idx = b * C * H * W + c * H * W + h * W + w;
                            int save_idx = (b - index * batch_size) * C * H * W + c * H * W + h * W + w;

                            batch.sample(save_idx) = samples(other_idx);
                        }
                    }
                }
            }
        }
        else
            throw runtime_error("Invalid dataloader samples or labels dimensions!");

        if (labels.size())
        {
            int classes = labels.getShape()[0];

            batch.label = CPUTensor({ classes, save_batch_size });

            for (int cl = 0; cl < classes; cl++)
            {
                for (int b = batch_size * index; b < (batch_size * index) + save_batch_size; b++)
                {
                    int other_idx = cl * nr_labels() + b;
                    int save_idx = cl * save_batch_size + (b - index * batch_size);

                    batch.label(save_idx) = labels(other_idx);
                }
            }
        }
        
        return batch;
    }

    void printMnistImage(const CPUTensor& img, int sample_idx)
    {
        for (int i = 0; i < 784; i++)
        {
            if (i % 28 == 0)
                cout << "\n";

            float value = img(i * img.getShape()[img.dim() - 1] + sample_idx);

            if (value > 0.7f)
                cout << "#";
            else if (value > 0.3f)
                cout << ".";
            else
                cout << " ";
        }
    }

    float choose_label(const Tensor& y, int idx)
    {
        if (y.dim() != 2)
            throw runtime_error("Tensor must be 2 dimensional!");

        if (idx >= y.getShape()[1])
            throw runtime_error("Invalid label index!");

        if (y.getShape()[0] == 1)
            return y.toCPU()(idx);

        Tensor y_labels = Tensor::argmax(y, 0);

        return y_labels.toCPU()(idx);
    }

    CPUTensor choose_img(const CPUTensor& X, int idx)
    {
        if (X.dim() != 4)
            throw runtime_error("Tensor must be 4 dimensional!");

        if (idx >= X.getShape()[0])
            throw runtime_error("Invalid image index!");

        int actual_idx = idx * X.getStride()[0];

        vector<int> new_shape;
        new_shape.push_back(1);

        for (int i = 1; i < X.getShape().size(); i++)
        {
            new_shape.push_back(X.getShape()[i]);
        }

        CPUTensor one_img(new_shape);

        for (int i = 0; i < X.getShape()[1]; i++)
        {
            for (int j = 0; j < X.getShape()[2]; j++)
            {
                for (int k = 0; k < X.getShape()[3]; k++)
                {
                    int one_idx = i * X.getStride()[1] + j * X.getStride()[2] + k * X.getStride()[3];
                    int the_idx = actual_idx + i * X.getStride()[1] + j * X.getStride()[2] + k * X.getStride()[3];

                    one_img(one_idx) = X(the_idx);
                }
            }
        }

        return one_img;
    }

    Dataset make_dataset(const cv::String& path, const vector<string>& classes, bool resize, int size)
    {
        filesystem::path root = path;
        int sample_counter = 0;
        vector<float> class_idxs;
        vector<float> data;
        vector<float> img_data;
        CPUTensor samples;
        CPUTensor labels;
        Dataset dataset(samples, labels);

        for (int i = 0; i < classes.size(); i++)
        {
            string class_name = classes[i];

            for (const auto& img_entry : filesystem::directory_iterator(root / class_name))
            {
                if(img_entry.is_regular_file())
                    std::cout << class_name << " -> " << img_entry.path().string() << '\n';

                if (!(img_entry.is_regular_file()))
                    continue;

                samples = io::load_img(img_entry.path().string(), resize, size);

                img_data = samples.getFloatVector();

                data.insert(data.end(), img_data.begin(), img_data.end());

                class_idxs.push_back(i);

                sample_counter++;
            }
        }

        if (samples.getShape().empty())
            throw runtime_error("No image was found!");

        dataset.samples.resize({ sample_counter, samples.getShape()[1], samples.getShape()[2], samples.getShape()[3] });
        dataset.samples = data;

        if (classes.size() == 2)
        {
            dataset.labels.resize({ 1, sample_counter });
            dataset.labels = class_idxs;
        }
        else
        {
            dataset.labels = CPUTensor::zeros({ static_cast<int>(classes.size()), sample_counter });
            for (int i = 0; i < class_idxs.size(); i++)
                dataset.labels(class_idxs[i] * sample_counter + i) = 1.0f;
        }
        dataset.class_labels = classes;

        return dataset;
    }

    DatasetSplits train_test_val_split(const Dataset& dataset, float test, float val, bool shuffle, int seed)
    {
        if (test < 0.0f)
            throw runtime_error("Test percentage value cannot be negative!");

        if (val < 0.0f)
            throw runtime_error("Validation percentage value cannot be negative!");

        if (dataset.samples.dim() != 4)
            throw runtime_error("Dataset samples must have shape (sample_count, C, H, W)!");

        if (dataset.labels.dim() != 2)
            throw runtime_error("Dataset labels must have shape (class_count, sample_count)!");

        int sample_count = dataset.samples.getShape()[0];
        vector<int> idxs(sample_count);
        iota(idxs.begin(), idxs.end(), 0);

        if (shuffle)
        {
            mt19937 rng(seed);
            std::shuffle(idxs.begin(), idxs.end(), rng);
        }

        int C = dataset.samples.getShape()[1];
        int H = dataset.samples.getShape()[2];
        int W = dataset.samples.getShape()[3];
        int classes = dataset.labels.getShape()[0];

        int test_samples = sample_count * test;
        int val_samples = (sample_count - test_samples) * val;
        int train_samples = sample_count - test_samples - val_samples;

        CPUTensor X_train({ train_samples, C, H, W });
        CPUTensor y_train({ classes, train_samples });

        CPUTensor X_test({ test_samples, C, H, W });
        CPUTensor y_test({ classes, test_samples });

        CPUTensor X_val({ val_samples, C, H, W });
        CPUTensor y_val({ classes, val_samples });

        Dataset train_data(X_train, y_train);
        Dataset test_data(X_test, y_test);
        Dataset val_data(X_val, y_val);

        DatasetSplits splits(train_data, test_data, val_data);

        if (train_samples >= val_samples && train_samples >= test_samples)
        {
            for (int i = 0; i < train_samples; i++)
            {
                int idx = idxs[i];
                for (int c = 0; c < C; c++)
                {
                    for (int h = 0; h < H; h++)
                    {
                        for (int w = 0; w < W; w++)
                        {
                            int train_idx = idx * C * H * W + c * H * W + h * W + w;
                            int train_splits_idx = i * C * H * W + c * H * W + h * W + w;
                            splits.train.samples(train_splits_idx) = dataset.samples(train_idx);
                            
                            if (i >= (train_samples - val_samples))
                            {
                                int new_idx = idxs[i + val_samples];
                                int new_splits_idx = i - (train_samples - val_samples);
                                int val_splits_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                int val_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                splits.val.samples(val_splits_idx) = dataset.samples(val_idx);
                            }
                            if (i >= (train_samples - test_samples))
                            {
                                int new_idx = idxs[i + val_samples + test_samples];
                                int new_splits_idx = i - (train_samples - test_samples);
                                int test_splits_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                int test_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                splits.test.samples(test_splits_idx) = dataset.samples(test_idx);
                            }             
                        }
                    }

                    for (int cl = 0; cl < classes; cl++)
                    {
                        int train_idx = cl * sample_count + idx;
                        int train_splits_idx = cl * train_samples + i;
                        splits.train.labels(train_splits_idx) = dataset.labels(train_idx);

                        if (i >= (train_samples - val_samples))
                        {
                            int new_idx = idxs[i + val_samples];
                            int new_splits_idx = i - (train_samples - val_samples);
                            int val_idx = cl * sample_count + new_idx;
                            int val_splits_idx = cl * val_samples + new_splits_idx;
                            splits.val.labels(val_splits_idx) = dataset.labels(val_idx);
                        }
                        if (i >= (train_samples - test_samples))
                        {
                            int new_idx = idxs[i + val_samples + test_samples];
                            int new_splits_idx = i - (train_samples - test_samples);
                            int test_idx = cl * sample_count + new_idx;
                            int test_splits_idx = cl * test_samples + new_splits_idx;
                            splits.test.labels(test_splits_idx) = dataset.labels(test_idx);
                        }
                    }
                }
            }
        }
        else if (val_samples >= train_samples && val_samples >= test_samples)
        {
            for (int i = 0; i < val_samples; i++)
            {
                int idx = idxs[i];
                for (int c = 0; c < C; c++)
                {
                    for (int h = 0; h < H; h++)
                    {
                        for (int w = 0; w < W; w++)
                        {
                            int val_idx = idx * C * H * W + c * H * W + h * W + w;
                            int val_splits_idx = i * C * H * W + c * H * W + h * W + w;
                            splits.val.samples(val_splits_idx) = dataset.samples(val_idx);

                            if (i >= (val_samples - train_samples))
                            {
                                int new_idx = idxs[i + train_samples];
                                int new_splits_idx = i - (val_samples - train_samples);
                                int train_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                int train_splis_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                splits.train.samples(train_splis_idx) = dataset.samples(train_idx);
                            }
                            if (i >= (val_samples - test_samples))
                            {
                                int new_idx = idxs[i + train_samples + test_samples];
                                int new_splits_idx = i - (val_samples - test_samples);
                                int test_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                int test_splits_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                splits.test.samples(test_splits_idx) = dataset.samples(test_idx);
                            }
                        }
                    }
                }

                for (int cl = 0; cl < classes; cl++)
                {
                    int val_idx = cl * sample_count + idx;
                    int val_splits_idx = cl * val_samples + i;
                    splits.val.labels(val_splits_idx) = dataset.labels(val_idx);

                    if (i >= (val_samples - train_samples))
                    {
                        int new_idx = idxs[i + train_samples];
                        int new_splits_idx = i - (val_samples - train_samples);
                        int train_idx = cl * sample_count + new_idx;
                        int train_splits_idx = cl * train_samples + new_splits_idx;
                        splits.train.labels(train_splits_idx) = dataset.labels(train_idx);
                    }
                    if (i >= (val_samples - test_samples))
                    {
                        int new_idx = idxs[i + train_samples + test_samples];
                        int new_splits_idx = i - (val_samples - test_samples);
                        int test_idx = cl * sample_count + new_idx;
                        int test_splits_idx = cl * test_samples + new_splits_idx;
                        splits.test.labels(test_splits_idx) = dataset.labels(test_idx);
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < test_samples; i++)
            {
                int idx = idxs[i];
                for (int c = 0; c < C; c++)
                {
                    for (int h = 0; h < H; h++)
                    {
                        for (int w = 0; w < W; w++)
                        {
                            int test_idx = idx * C * H * W + c * H * W + h * W + w;
                            int test_splits_idx = i * C * H * W + c * H * W + h * W + w;
                            splits.test.samples(test_splits_idx) = dataset.samples(test_idx);

                            if (i >= (test_samples - train_samples))
                            {
                                int new_idx = idxs[i + train_samples];
                                int new_splits_idx = i - (test_samples - train_samples);
                                int train_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                int train_splits_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                splits.train.samples(train_splits_idx) = dataset.samples(train_idx);
                            }

                            if (i >= (test_samples - val_samples))
                            {
                                int new_idx = idxs[i + train_samples + val_samples];
                                int new_splits_idx = i - (test_samples - val_samples);
                                int val_idx = new_idx * C * H * W + c * H * W + h * W + w;
                                int val_splits_idx = new_splits_idx * C * H * W + c * H * W + h * W + w;
                                splits.val.samples(val_splits_idx) = dataset.samples(val_idx);
                            }
                        }
                    }
                }

                for (int cl = 0; cl < classes; cl++)
                {
                    int test_idx = cl * sample_count + idx;
                    int test_splits_idx = cl * test_samples + i;
                    splits.test.labels(test_splits_idx) = dataset.labels(test_idx);

                    if (i >= (test_samples - train_samples))
                    {
                        int new_idx = idxs[i + train_samples];
                        int new_splits_idx = i - (test_samples - train_samples);
                        int train_idx = cl * sample_count + new_idx;
                        int train_splits_idx = cl * train_samples + new_splits_idx;
                        splits.train.labels(train_splits_idx) = dataset.labels(train_idx);
                    }

                    if (i >= (test_samples - val_samples))
                    {
                        int new_idx = idxs[i + train_samples + val_samples];
                        int new_splits_idx = i - (test_samples - val_samples);
                        int val_idx = cl * sample_count + new_idx;
                        int val_splits_idx = cl * val_samples + new_splits_idx;
                        splits.val.labels(val_splits_idx) = dataset.labels(val_idx);
                    }
                }
            }
        }

        return splits;
    }

    DatasetSplits make_and_split(const cv::String& path, const vector<string>& classes, bool resize, int size)
    {
        filesystem::path root = path;
        CPUTensor X_train;
        CPUTensor X_test;
        CPUTensor X_val;

        CPUTensor y_train;
        CPUTensor y_test;
        CPUTensor y_val;

        Dataset train_data(X_train, y_train);
        Dataset test_data(X_test, y_test);
        Dataset val_data(X_val, y_val);

        DatasetSplits splits(train_data, test_data, val_data);

        for (const auto& split : filesystem::directory_iterator(root))
        {
            if (!split.is_directory())
                continue;

            if (split.path().filename().string() == "train")
                splits.train = make_dataset(split.path().string(), classes, resize, size);
            else if (split.path().filename().string() == "test")
                splits.test = make_dataset(split.path().string(), classes, resize, size);
            else if (split.path().filename().string() == "val")
                splits.val = make_dataset(split.path().string(), classes, resize, size);
            else
                throw runtime_error("Invalid folder name!");
        }

        return splits;
    }

    vector<string> labels_from_indices(const CPUTensor& indices, const vector<string>& classes)
    {
        vector<string> labels;

        for (int i = 0; i < indices.size(); i++)
        {
            labels.push_back(classes[indices(i)]);
        }

        return labels;
    }

    vector<filesystem::path> sorted_paths(const filesystem::path& path)
    {
        vector<filesystem::path> paths;

        for (const auto& img : filesystem::directory_iterator(path))
        {
            if (!(img.is_regular_file()) || (img.path().extension() != ".png" && img.path().extension() != ".jpg" && img.path().extension() != ".jpeg"))
                continue;

            paths.push_back(img);
        }

        sort(paths.begin(), paths.end());

        return paths;
    }

    vector<ImgPred> load_and_predict_with_labels(const fulcrum::nn::CNN_model& model, const filesystem::path& path, const vector<string>& classes, bool type, int batch_size, bool resize, int size)
    {
        vector<filesystem::path> paths = sorted_paths(path);

        CPUTensor imgs = io::load_imgs(paths, resize, size);

        DataLoader imgs_loader(imgs, batch_size);

        CPUTensor predictions = predict_cnn_custom(model, imgs_loader, type);

        vector<string> labels = labels_from_indices(predictions, classes);

        if (paths.size() != labels.size())
            throw runtime_error("Expected every image to have one label!");

        vector<ImgPred> results(paths.size());

        for (int i = 0; i < results.size(); i++)
        {
            results[i] = { paths[i], labels[i] };
        }

        return results;
    }

    CPUTensor create_mask(const CPUTensor& rand, float probability)
    {
        if (probability < 0.0f || probability > 1.0f)
            throw runtime_error("Probability must be between [0, 1]!");

        int batch = rand.getShape()[0];
        int part = lround(batch * probability);

        vector<float> data = rand.getFloatVector();
        vector<int> indices(batch);
        iota(indices.begin(), indices.end(), 0);

        sort(indices.begin(), indices.end(), [&](int a, int b) {return data[a] < data[b]; });

        CPUTensor mask = CPUTensor::zeros({ batch, 1, 1, 1 });
        for (int i = 0; i < part; i++)
            mask(indices[i]) = 1.0f;

        return mask;
    }

    CPUTensor& warp_image(CPUTensor& image, int img_index, float degrees, float scale, float x_fraction, float y_fraction)
    {
        if (image.dim() != 4)
            throw runtime_error("Tensor must be 4 dimensional!");

        int C = image.getShape()[1];
        int H = image.getShape()[2];
        int W = image.getShape()[3];

        const cv::Point2f center((W - 1.0f) / 2, (H - 1.0f) / 2);
        cv::Mat rot_matrix = cv::getRotationMatrix2D(center, degrees, scale);
        rot_matrix.at<double>(0, 2) += x_fraction * W;
        rot_matrix.at<double>(1, 2) += y_fraction * H;

        float* data = image.getFloatData();
        cv::Mat warped;

        for (int c = 0; c < C; c++)
        {
            size_t idx = img_index * C * H * W + c * H * W;
            cv::Mat plane(H, W, CV_32FC1, data + idx);

            cv::warpAffine(plane, warped, rot_matrix, cv::Size(W, H), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));

            warped.copyAt(plane);
        }

        return image;
    }

    Tensor& augment(Tensor& images, const AugmentConfig& config)
    {
        //nvtxRangePushA("aug.color");

        int batch = images.getShape()[0];
        int N = images.getShape()[2];
        int M = images.getShape()[3];

        Tensor finalb, finalc, finalg, finaln;

        if (config.brightness.percentage)
        {
            CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
            Tensor mask = create_mask(rand, config.brightness.percentage).toCUDA();

            Tensor values = Tensor::randomUniform({ batch, 1, 1, 1 }, config.brightness.min_val, config.brightness.max_val);

            finalb = values * mask;

            //images = images + values * mask;
        }
        if (config.contrast.percentage)
        {
            CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
            Tensor mask = create_mask(rand, config.contrast.percentage).toCUDA();

            Tensor values = Tensor::randomUniform({ batch, 1, 1, 1 }, config.contrast.min_val, config.contrast.max_val);

            finalc = (values - 1.0f) * mask + 1.0f;

            //Tensor augmented = (images - config.contrast.pivot) * (values)+config.contrast.pivot;

            //images = images + (augmented - images) * mask;
        }
        if (config.gain.percentage)
        {
            CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
            Tensor mask = create_mask(rand, config.gain.percentage).toCUDA();

            Tensor values = Tensor::randomUniform({ batch, images.getShape()[1], 1, 1 }, config.gain.min_val, config.gain.max_val);

            finalg = (values - 1.0f) * mask + 1.0f;

            //Tensor augmented = images * values;

            //images = images + (augmented - images) * mask;
        }
        if (config.noise.percentage)
        {
            CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
            Tensor mask = create_mask(rand, config.noise.percentage).toCUDA();

            Tensor values = Tensor::randomUniform(images.getShape(), config.noise.min_val, config.noise.max_val);

            finaln = values * mask;

            //images = images + values * mask;
        }

        //cudaDeviceSynchronize();
        //nvtxRangePop();

        CPUTensor vals_rot;
        CPUTensor vals_shift_x;
        CPUTensor vals_shift_y;
        CPUTensor vals_zoom;
        CPUTensor mask_rot, mask_shift, mask_zoom;

        if (config.rotation.percentage || config.shift.percentage || config.zoom.percentage)
        {
            //nvtxRangePushA("aug.geometry");

            if (config.rotation.percentage)
            {
                CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
                mask_rot = create_mask(rand, config.rotation.percentage);
                vals_rot = CPUTensor::randomUniform({ batch }, config.rotation.min_degrees, config.rotation.max_degrees);
            }
            if (config.shift.percentage)
            {
                CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
                mask_shift = create_mask(rand, config.shift.percentage);
                vals_shift_x = CPUTensor::randomUniform({ batch }, config.shift.min_fraction * M, config.shift.max_fraction * M);
                vals_shift_y = CPUTensor::randomUniform({ batch }, config.shift.min_fraction * N, config.shift.max_fraction * N);
            }
            if (config.zoom.percentage)
            {
                CPUTensor rand = CPUTensor::randomUniform({ batch }, 0.0f, 1.0f);
                mask_zoom = create_mask(rand, config.zoom.percentage);
                vals_zoom = CPUTensor::randomUniform({ batch }, config.zoom.min_scale, config.zoom.max_scale);
            }
            
            //cudaDeviceSynchronize();
            //nvtxRangePop();
        }

        CPUTensor rotationMatrices({ batch, 2, 3 });
        CPUTensor center({ 1, 2 });
        center = vector<float>{ (M - 1.0f) / 2, (N - 1.0f) / 2 };

        for (int i = 0; i < batch; i++)
        {
            float shift_x = (config.shift.percentage && mask_shift(i)) ? vals_shift_x(i) : 0.0f;
            float shift_y = (config.shift.percentage && mask_shift(i)) ? vals_shift_y(i) : 0.0f;
            float zoom = (config.zoom.percentage && mask_zoom(i)) ? vals_zoom(i) : 1.0f;
            float rot = (config.rotation.percentage && mask_rot(i)) ? vals_rot(i) : 0.0f;
            CPUTensor rotationMatrix = createRotationMatrix_inverse(center, shift_x, shift_y, zoom, rot);

            int image_idx = i * 6;
            rotationMatrices(image_idx + 0) = rotationMatrix(0);
            rotationMatrices(image_idx + 1) = rotationMatrix(1);
            rotationMatrices(image_idx + 2) = rotationMatrix(2);
            rotationMatrices(image_idx + 3) = rotationMatrix(3);
            rotationMatrices(image_idx + 4) = rotationMatrix(4);
            rotationMatrices(image_idx + 5) = rotationMatrix(5);
        }

        launch_augmentation(images, rotationMatrices.toCUDA(), finalb, finalc, finalg, finaln, config.contrast.pivot);

        images = Tensor::clipT(images, 0.0f, 1.0f);

        return images;
    }
}
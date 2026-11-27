#include "network.hpp"
#include <random>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <fstream>
#include <cstdint>
// static (internal linkage) only visible in this .cpp file

const char* to_string(Activation a) {
	switch (a) {
	case Activation::Sigmoid: return "sigmoid";
	case Activation::ReLU:    return "relu";
	}
	return "unknown";
}

Network::Network(const std::vector <std::size_t>& sizes, Activation act) : act_(act) {
	if (sizes.size() < 2) {
		throw std::invalid_argument("Network: need at least input and output sizes");
	}
	for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
		layers_.emplace_back(sizes[i], sizes[i + 1]);
	}
	init_weights();
}

void Network::init_weights() {
	std::mt19937 gen(42);

	for (Layer& layer : layers_) {

		const std::size_t n_in = layer.weights.cols();
		const std::size_t n_out = layer.weights.rows();

		// He (ReLU): sqrt(2/n_in). ReLU zeroes half its inputs, so double the
		// variance to keep activations the same scale layer to layer.
		// Xavier/Glorot (sigmoid): sqrt(2/(n_in+n_out)).
		const float fan = static_cast<float>(act_ == Activation::ReLU ? n_in : n_in + n_out);
		const float stddev = std::sqrt(2.0f / fan);
		std::normal_distribution<float> dist(0.0f, stddev);

		for (std::size_t r = 0; r < n_out;++r) {
			for (std::size_t c = 0; c < n_in;++c) {
				layer.weights(r, c) = dist(gen);
			}
		} // biases are initialized to zero
	}

}

void Network::print_weights_stats() const {
	for (std::size_t li = 0; li < layers_.size(); ++li) {
		const Matrix& w = layers_[li].weights;
		const std::size_t n = w.rows() * w.cols();

		float sum = 0.0f, mn = std::numeric_limits<float>::max(),
			mx = std::numeric_limits<float>::lowest();
		
		for (std::size_t r = 0; r < w.rows(); ++r) {
			for (std::size_t c = 0; c < w.cols(); ++c) {
				float v = w(r, c);
				sum += v;
				mn = (v < mn) ? v : mn;
				mx = (v > mx) ? v : mx;
			}
		}

		const float mean = sum / static_cast<float>(n);

		float sq = 0.0f;
		for (std::size_t r = 0; r < w.rows(); ++r) {
			for (std::size_t c = 0; c < w.cols(); ++c) {
				float d = w(r, c) - mean;
				sq += d * d;
			}
		}

		const float stddev = std::sqrt(sq / static_cast<float>(n));

		std::cout << "layer "<< li <<" ("<<w.rows()<<"x"<<w.cols()<<"):  "
			<<"mean= "<<mean<< ", stddev="<<stddev
			<< " min=" << mn << ", max=" << mx << "\n";
	}

}

double Network::forward_flops_per_sample() const {
	double flops = 0.0;
	for (const Layer& layer : layers_) {
		flops += 2.0 * static_cast<double>(layer.weights.rows()) *
			static_cast<double>(layer.weights.cols());
	}
	return flops;
}

double Network::train_flops_per_sample() const {
	double flops = 0.0;
	for (std::size_t l = 0; l < layers_.size(); ++l) {
		const double mk = static_cast<double>(layers_[l].weights.rows()) *
			static_cast<double>(layers_[l].weights.cols());   // n_out * n_in
		flops += 2.0 * mk;              // forward:  W · a
		flops += 2.0 * mk;              // backward: dW = delta · aᵀ
		if (l > 0) flops += 2.0 * mk;   // backward: Wᵀ · delta (layer 0 has no input grad)
	}
	return flops;
}

static float sigmoid(float z) {
	return 1.0f / (1.0f + std::exp(-z));
}

static float relu(float z) {
	return z > 0.0f ? z : 0.0f;
}

// Activation slopes written in terms of the *output* a = f(z), so backward
// only needs the stored activations, not z.
static float sigmoid_deriv(float a) { return a * (1.0f - a); }
static float relu_deriv(float a) { return a > 0.0f ? 1.0f : 0.0f; }   // a > 0 exactly when z > 0

// applies softmax function to every column of a matrix z
static Matrix softmax_cols(const Matrix& z) {
	Matrix result(z.rows(), z.cols());

	for (std::size_t j = 0; j < z.cols(); ++j) {
		float col_max = z(0, j);
		for (std::size_t i = 1; i < z.rows(); ++i) {
			col_max = (z(i, j) > col_max) ? z(i, j) : col_max;
		}

		float sum = 0.0f;
		for (std::size_t i = 0; i < z.rows(); ++i) {
			float e = std::exp(z(i, j) - col_max);
			result(i, j) = e;
			sum += e;
		}

		for (std::size_t i = 0; i < z.rows(); ++i) {
			result(i, j) /= sum;
		}

	}

	return result;
}

std::vector<Matrix> Network::forward(const Matrix& input)const {
	std::vector<Matrix> activations;
	activations.reserve(layers_.size() + 1);
	activations.push_back(input);

	for (std::size_t li = 0; li < layers_.size(); ++li) {
		const Layer& layer = layers_[li];
		const Matrix& x = activations.back();

		Matrix z = layer.weights.matmul(x).add_col_vector(layer.biases);

		const bool is_output = (li + 1 == layers_.size());
		if (is_output) {
			activations.push_back(softmax_cols(z));
		}
		else {
			activations.push_back(act_ == Activation::ReLU ? z.apply(relu) : z.apply(sigmoid));
		}
		
	}

	return activations;
}

float Network::cross_entropy_loss(const Matrix& pred, const Matrix& labels) {
	if( pred.rows() != labels.rows() || pred.cols() != labels.cols() ) {
		throw std::invalid_argument(
			"cross_entropy_loss: pred (" + std::to_string(pred.rows()) + "x" +
			std::to_string(pred.cols()) + ") vs labels (" +
			std::to_string(labels.rows()) + "x" + std::to_string(labels.cols()) +
			") - dimensions don't match");
	}
	constexpr float EPS = 1e-7f; // small value to avoid log(0)
	float loss = 0.0f;

	for (std::size_t i = 0; i < pred.rows();++i) {
		for (std::size_t j = 0; j < pred.cols();++j) {
			const float y = labels(i, j);
			if(y!=0.0f){
				loss -= y * std::log(pred(i, j) + EPS);
			}
		}
	}

	return loss / static_cast<float>(pred.cols());

}



std::vector<LayerGrad> Network::backward(const std::vector<Matrix>& activations,
										const Matrix& labels) const {
	const std::size_t L = layers_.size();
	const float B = static_cast<float>(labels.cols());

	std::vector<LayerGrad> grads;
	grads.reserve(L); // makes space for three layers, no reallocation
	// Intialise gradients of weights and biases
	for (const Layer& layer : layers_) {
		grads.push_back({ Matrix(layer.weights.rows(), layer.weights.cols()),
			Matrix(layer.biases.rows(), 1) });

	}

	// Delta = (P-Y)/B. P softmax predictions. P-Y: output error
	// average over the batch B.
	Matrix delta = activations.back().subtract(labels).scale(1.0f / B);
	
	for (std::size_t i = L; i > 0;--i) {
		const std::size_t l = i - 1;
		const Matrix& a_prev = activations[l];

		grads[l].dW = delta.matmul(a_prev.transpose()); // weight gradient, delta · a_prevᵀ
		grads[l].db = delta.row_sums(); // bias gradient, sum accross batch

		if (l > 0) {
			// layer 0 has nothing before it; otherwise, activation slope at each unit
			const Matrix slope = act_ == Activation::ReLU ? a_prev.apply(relu_deriv)
				: a_prev.apply(sigmoid_deriv);

			delta = layers_[l].weights.transpose() // send error back through W
				.matmul(delta)						// error at previous layer's output
				.hadamard(slope);					// through that layer's activation

		}
	}

	return grads;
}

void Network::update(const std::vector<LayerGrad>& grads, float lr) {
	if (grads.size() != layers_.size()) {
		throw std::invalid_argument(
			"update: got " + std::to_string(grads.size()) +" gradients for " +
			std::to_string(layers_.size()) + " layers");
	}

	for (std::size_t l = 0; l < layers_.size(); ++l) {
		// W -= lr·dW and b -= lr·db, in place (no temporary matrices).
		// Bit-identical to W - (lr·dW): (-lr)·x == -(lr·x) exactly in floating point.
		layers_[l].weights.add_scaled(grads[l].dW, -lr);
		layers_[l].biases.add_scaled(grads[l].db, -lr);
	}

}

// File format (all little-endian on x86):
//   uint32 magic, [NNC2 only: uint32 activation], uint64 layer count,
//   then per layer: [rows, cols, floats...] for weights, then biases.
// NNC1 files predate the activation field and are always sigmoid.
constexpr std::uint32_t MODEL_MAGIC_V1 = 0x4E4E4331;   // "NNC1"
constexpr std::uint32_t MODEL_MAGIC = 0x4E4E4332;      // "NNC2": current

static void write_u64(std::ofstream& out, std::uint64_t v) {
	out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

static std::uint64_t read_u64(std::ifstream& in) {
	std::uint64_t v = 0;
	in.read(reinterpret_cast<char*>(&v), sizeof(v));
	if (!in) throw std::runtime_error("load: file truncated");
	return v;
}

static void write_matrix(std::ofstream& out, const Matrix& m) {
	write_u64(out, m.rows());
	write_u64(out, m.cols());
	out.write(reinterpret_cast<const char*>(m.data()),
		static_cast<std::streamsize>(m.rows() * m.cols() * sizeof(float)));
}

static void read_matrix_into(std::ifstream& in, Matrix& m) {
	const std::uint64_t rows = read_u64(in);
	const std::uint64_t cols = read_u64(in);
	if (rows != m.rows() || cols != m.cols()) {
		throw std::runtime_error(
			"load: file has a (" + std::to_string(rows) + "x" + std::to_string(cols) +
			") matrix, network expects (" + std::to_string(m.rows()) + "x" +
			std::to_string(m.cols()) + ")");
	}

	in.read(reinterpret_cast<char*>(m.data()),
		static_cast<std::streamsize>(rows * cols * sizeof(float)));
	if (!in) throw std::runtime_error("load: file truncated");
}

void Network::save(const std::string& path) const {
	std::ofstream out(path, std::ios::binary);
	if (!out) throw std::runtime_error("save: could not open " + path);

	out.write(reinterpret_cast<const char*>(&MODEL_MAGIC), sizeof(MODEL_MAGIC));
	const auto act = static_cast<std::uint32_t>(act_);
	out.write(reinterpret_cast<const char*>(&act), sizeof(act));
	write_u64(out, layers_.size());

	for (const Layer& layer : layers_) {
		write_matrix(out, layer.weights);
		write_matrix(out, layer.biases);
	}
}

void Network::load(const std::string& path) {
	std::ifstream in(path, std::ios::binary);
	if (!in) throw std::runtime_error("load: could not open " + path);

	std::uint32_t magic = 0;
	in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	if (!in || (magic != MODEL_MAGIC && magic != MODEL_MAGIC_V1)) {
		throw std::runtime_error("load: " + path + " is not a model file");
	}

	Activation file_act = Activation::Sigmoid;   // NNC1 default
	if (magic == MODEL_MAGIC) {
		std::uint32_t a = 0;
		in.read(reinterpret_cast<char*>(&a), sizeof(a));
		if (!in) throw std::runtime_error("load: file truncated");
		if (a > static_cast<std::uint32_t>(Activation::ReLU)) {
			throw std::runtime_error("load: unknown activation id " + std::to_string(a));
		}
		file_act = static_cast<Activation>(a);
	}

	const std::uint64_t n = read_u64(in);
	if (n != layers_.size()) {
		throw std::runtime_error("load: file has "+ std::to_string(n)+
			" layers, network has " + std::to_string(layers_.size()));
	}

	for (Layer& layer : layers_) {
		read_matrix_into(in, layer.weights);
		read_matrix_into(in, layer.biases);
	}
	act_ = file_act;   // only after everything loaded, so a failed load changes nothing visible
}
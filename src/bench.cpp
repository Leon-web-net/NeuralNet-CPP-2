// Per-operation timing breakdown of one training step, at the real network
// shapes. Answers "where does the time go?" before optimising anything.
//   bench            -> breakdown of a training step + standalone matmul GFLOP/s
#include "config.hpp"
#include "matrix.hpp"
#include "mnist.hpp"
#include "network.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
	using Clock = std::chrono::steady_clock;

	constexpr int SAMPLES = 30;          // independent timings per measurement
	constexpr int CALLS_PER_SAMPLE = 10; // calls inside one timing, so tiny ops (~20 us)
	                                     // aren't swamped by clock resolution

	// Milliseconds per call, over SAMPLES samples.
	struct Stats {
		double mean;
		double stddev;   // spread between samples: run-to-run noise
		double min;      // best case: least disturbed by the OS
	};

	template <class F>
	Stats time_ms(F&& fn) {
		for (int w = 0; w < 3; ++w) fn();   // warm-up: caches, page faults, allocator

		std::vector<double> ms(SAMPLES);
		for (double& s : ms) {
			const auto t0 = Clock::now();
			for (int c = 0; c < CALLS_PER_SAMPLE; ++c) fn();
			const auto t1 = Clock::now();
			s = std::chrono::duration<double, std::milli>(t1 - t0).count() / CALLS_PER_SAMPLE;
		}

		double sum = 0.0;
		for (double s : ms) sum += s;
		const double mean = sum / SAMPLES;
		double sq = 0.0;
		for (double s : ms) sq += (s - mean) * (s - mean);
		return { mean, std::sqrt(sq / (SAMPLES - 1)), *std::min_element(ms.begin(), ms.end()) };
	}

	Matrix random_matrix(std::size_t rows, std::size_t cols, std::mt19937& gen) {
		std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
		Matrix m(rows, cols);
		for (std::size_t i = 0; i < rows; ++i)
			for (std::size_t j = 0; j < cols; ++j) m(i, j) = dist(gen);
		return m;
	}

	void header() {
		std::cout << "  " << std::left << std::setw(34) << "" << std::right
			<< std::setw(9) << "mean ms" << std::setw(10) << "+/- sd" << std::setw(9) << "min ms"
			<< std::setw(9) << "% step" << std::setw(10) << "GFLOP/s" << "\n";
	}

	// GFLOP/s is computed from the mean (the typical speed, not the best case).
	void row(const std::string& name, const Stats& s, double step_ms, double flops = 0.0) {
		std::cout << "  " << std::left << std::setw(34) << name << std::right << std::fixed
			<< std::setprecision(3) << std::setw(9) << s.mean << std::setw(10) << s.stddev
			<< std::setw(9) << s.min
			<< std::setprecision(1) << std::setw(9) << 100.0 * s.mean / step_ms;
		if (flops > 0.0) std::cout << std::setprecision(2) << std::setw(10) << flops / s.mean / 1e6;
		std::cout << "\n";
	}

	// Keeps results "used" so the optimiser can't delete the work being timed.
	volatile float sink = 0.0f;
}

int main() {
	const TrainConfig cfg;
	const std::size_t B = cfg.batch;
	std::mt19937 gen(1);

	// A dataset-shaped image matrix (784 x 42000) so gather_cols sees real
	// memory sizes; contents don't matter for timing.
	constexpr std::size_t N_IMAGES = 42000;
	const Matrix images = random_matrix(mnist::IMAGE_SIZE, N_IMAGES, gen);
	Matrix labels(mnist::NUM_CLASSES, N_IMAGES);
	for (std::size_t j = 0; j < N_IMAGES; ++j) labels(j % mnist::NUM_CLASSES, j) = 1.0f;

	std::vector<std::size_t> idx(N_IMAGES);
	std::iota(idx.begin(), idx.end(), std::size_t{ 0 });
	std::shuffle(idx.begin(), idx.end(), gen);
	const std::vector<std::size_t> b_idx(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(B));

	Network net(cfg.layer_sizes, cfg.activation);
	const Matrix Xb = images.gather_cols(b_idx);
	const Matrix Yb = labels.gather_cols(b_idx);
	const std::vector<Matrix> acts = net.forward(Xb);
	const std::vector<LayerGrad> grads = net.backward(acts, Yb);

	// ---- whole phases of one training step
	const Stats t_gather = time_ms([&] {
		sink = images.gather_cols(b_idx)(0, 0) + labels.gather_cols(b_idx)(0, 0); });
	const Stats t_fwd = time_ms([&] { sink = net.forward(Xb).back()(0, 0); });
	const Stats t_loss = time_ms([&] { sink = Network::cross_entropy_loss(acts.back(), Yb); });
	const Stats t_bwd = time_ms([&] { sink = net.backward(acts, Yb)[0].dW(0, 0); });
	// update() changes the weights; with lr = 0 it does the same work without drifting.
	const Stats t_upd = time_ms([&] { net.update(grads, 0.0f); });
	// The whole step timed as one unit (a real measurement, not the sum of the parts).
	const Stats t_step = time_ms([&] {
		const Matrix X = images.gather_cols(b_idx);
		const Matrix Y = labels.gather_cols(b_idx);
		const std::vector<Matrix> a = net.forward(X);
		sink = Network::cross_entropy_loss(a.back(), Y);
		net.update(net.backward(a, Y), 0.0f);
	});
	const double step = t_step.mean;

	const double fwd_flops = net.forward_flops_per_sample() * static_cast<double>(B);
	const double bwd_flops = (net.train_flops_per_sample() - net.forward_flops_per_sample()) *
		static_cast<double>(B);

	std::cout << "training step, batch " << B << " (" << cfg.layer_sizes.size() - 1 << " layers), "
		<< SAMPLES << " samples x " << CALLS_PER_SAMPLE << " calls each\n";
	header();
	row("gather_cols (images+labels)", t_gather, step);
	row("forward", t_fwd, step, fwd_flops);
	row("cross_entropy_loss", t_loss, step);
	row("backward", t_bwd, step, bwd_flops);
	row("update", t_upd, step);
	row("WHOLE STEP (timed together)", t_step, step, fwd_flops + bwd_flops);
	std::cout << "  -> " << std::setprecision(2) << step * 525.0 / 1000.0
		<< " s per epoch (525 batches)\n\n";

	// ---- individual ops at the first (largest) layer's shapes
	const Matrix& W0 = net.layer(0).weights;            // 256 x 784
	const Matrix d0 = random_matrix(W0.rows(), B, gen); // delta at layer 0: 256 x 64
	const Matrix& W1 = net.layer(1).weights;            // 128 x 256
	const Matrix d1 = random_matrix(W1.rows(), B, gen); // delta at layer 1: 128 x 64
	const double big = 2.0 * static_cast<double>(W0.rows()) * static_cast<double>(W0.cols()) * B;
	const double mid = 2.0 * static_cast<double>(W1.rows()) * static_cast<double>(W1.cols()) * B;

	std::cout << "layer-0/1 ops (per call)\n";
	header();
	row("W0 . X        (256x784)(784x64)", time_ms([&] { sink = W0.matmul(Xb)(0, 0); }), step, big);
	row("X.transpose() (784x64)", time_ms([&] { sink = Xb.transpose()(0, 0); }), step);
	row("dW0 = d . Xt  (incl. transpose)",
		time_ms([&] { sink = d0.matmul(Xb.transpose())(0, 0); }), step, big);
	row("W1.transpose() (128x256)", time_ms([&] { sink = W1.transpose()(0, 0); }), step);
	row("W1t . d1      (incl. transpose)",
		time_ms([&] { sink = W1.transpose().matmul(d1)(0, 0); }), step, mid);
	const Matrix z = W0.matmul(Xb);
	row("apply(relu)   (256x64)",
		time_ms([&] { sink = z.apply([](float v) { return v > 0.0f ? v : 0.0f; })(0, 0); }), step);
	Matrix W_copy = W0;
	row("W += a*dW     (256x784, in place)",
		time_ms([&] { W_copy.add_scaled(W0, 0.0f); sink = W_copy(0, 0); }), step);
	row("W - lr*dW     (old way, 2 temps)",
		time_ms([&] { sink = W0.subtract(W0.scale(0.1f))(0, 0); }), step);
	return 0;
}

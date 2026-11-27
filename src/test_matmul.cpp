// Correctness test for every matmul implementation: compares against a plain
// reference triple loop on odd, non-square sizes (so remainder/edge handling
// in tiled or vectorised code gets exercised). Exit code 0 = all pass.
#include "matrix.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <string>

namespace {
	Matrix random_matrix(std::size_t rows, std::size_t cols, std::mt19937& gen) {
		std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
		Matrix m(rows, cols);
		for (std::size_t i = 0; i < rows; ++i)
			for (std::size_t j = 0; j < cols; ++j) m(i, j) = dist(gen);
		return m;
	}

	// Deliberately the simplest possible version. Never optimise this one.
	Matrix reference_matmul(const Matrix& a, const Matrix& b) {
		Matrix c(a.rows(), b.cols());
		for (std::size_t i = 0; i < a.rows(); ++i)
			for (std::size_t j = 0; j < b.cols(); ++j) {
				double sum = 0.0;   // double: the reference should be the accurate one
				for (std::size_t p = 0; p < a.cols(); ++p) sum += double(a(i, p)) * double(b(p, j));
				c(i, j) = static_cast<float>(sum);
			}
		return c;
	}

	// Relative tolerance: float summation order may legitimately differ once
	// code is vectorised or tiled, so don't demand bit-identical results.
	bool check(const std::string& name, const Matrix& got, const Matrix& want) {
		if (got.rows() != want.rows() || got.cols() != want.cols()) {
			std::cout << "FAIL " << name << ": shape " << got.rows() << "x" << got.cols()
				<< ", want " << want.rows() << "x" << want.cols() << "\n";
			return false;
		}
		float worst = 0.0f;
		for (std::size_t i = 0; i < got.rows(); ++i)
			for (std::size_t j = 0; j < got.cols(); ++j) {
				const float err = std::abs(got(i, j) - want(i, j)) /
					std::max(1.0f, std::abs(want(i, j)));
				worst = std::max(worst, err);
			}
		const bool ok = worst < 1e-4f;
		std::cout << (ok ? "PASS " : "FAIL ") << name << "  worst rel err " << worst << "\n";
		return ok;
	}
}

int main() {
	std::mt19937 gen(1);
	bool ok = true;

	// (m, d, n): 1s for degenerate edges, odd primes for remainders, plus the
	// real network shapes.
	const std::size_t shapes[][3] = {
		{ 1, 1, 1 }, { 1, 7, 1 }, { 7, 1, 5 }, { 37, 53, 29 }, { 64, 64, 64 },
		{ 256, 784, 64 }, { 10, 128, 64 },
	};

	for (const auto& s : shapes) {
		const std::size_t m = s[0], d = s[1], n = s[2];
		const std::string tag = "(" + std::to_string(m) + "x" + std::to_string(d) + ")(" +
			std::to_string(d) + "x" + std::to_string(n) + ")";

		const Matrix a = random_matrix(m, d, gen);
		const Matrix b = random_matrix(d, n, gen);
		const Matrix want = reference_matmul(a, b);

		ok &= check("matmul    " + tag, a.matmul(b), want);
	}

	std::cout << (ok ? "all passed\n" : "SOME FAILED\n");
	return ok ? 0 : 1;
}

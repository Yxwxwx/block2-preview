/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#pragma once

#include "../core/complex_matrix_functions.hpp"
#include "../core/symmetry.hpp"
#include "mps_unfused.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace block2 {

template <typename FP> struct RRRankOptions {
    FP dependency_abs = FP(1E-12), dependency_rel = FP(1E-12);
    FP extraction_abs = FP(1E-12), extraction_rel = FP(1E-12);
    FP rr_truncation = FP(0), protected_loss_tol = FP(1E-10);

    void validate() const {
        for (FP value : {dependency_abs, dependency_rel, extraction_abs,
                         extraction_rel, rr_truncation, protected_loss_tol})
            if (!std::isfinite(value) || value < FP(0))
                throw std::invalid_argument("RR thresholds must be finite and nonnegative");
    }
};

namespace rr_detail {

template <typename T> void write_value(std::ostream &stream, const T &value) {
    stream.write(reinterpret_cast<const char *>(&value), sizeof(T));
    if (!stream) throw std::runtime_error("Cannot write RR checkpoint");
}
inline void write_string(std::ostream &stream, const std::string &value) {
    write_value(stream, uint64_t(value.size()));
    stream.write(value.data(), value.size());
    if (!stream) throw std::runtime_error("Cannot write RR checkpoint string");
}

struct CheckpointReader {
    std::istream &stream;
    uint64_t remaining;
    CheckpointReader(std::istream &stream, uint64_t max_bytes) : stream(stream) {
        const auto start = stream.tellg();
        stream.seekg(0, std::ios::end);
        const auto end = stream.tellg();
        if (start < 0 || end < start || uint64_t(end - start) > max_bytes)
            throw std::invalid_argument("RR checkpoint exceeds read budget or is not seekable");
        remaining = uint64_t(end - start);
        stream.seekg(start);
    }
    void read(void *data, uint64_t count) {
        if (count > remaining || count > uint64_t(std::numeric_limits<std::streamsize>::max()))
            throw std::invalid_argument("Truncated or oversized RR checkpoint field");
        stream.read(static_cast<char *>(data), static_cast<std::streamsize>(count));
        if (!stream) throw std::runtime_error("Cannot read RR checkpoint");
        remaining -= count;
    }
    template <typename T> T value() { T result; read(&result, sizeof(T)); return result; }
    uint64_t count(uint64_t item_size) {
        uint64_t n = value<uint64_t>();
        if (!item_size || n > remaining / item_size)
            throw std::invalid_argument("RR checkpoint count exceeds remaining payload");
        return n;
    }
    std::string string() {
        const uint64_t n = count(1);
        std::string result(n, '\0');
        if (n) read(&result[0], n);
        return result;
    }
};

template <typename S, typename FL>
void validate_prefix(const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &chain) {
    for (const auto &tensor : chain) {
        if (!tensor) throw std::invalid_argument("Null RR prefix tensor");
        for (const auto &sector : tensor->data)
            for (const auto &block : sector) {
                if (!block.second || !block.second->data ||
                    block.second->shape.size() != 3)
                    throw std::invalid_argument("Invalid RR prefix block");
                size_t count = 1;
                for (MKL_INT dim : block.second->shape) {
                    if (dim < 0 || (dim && count >
                        size_t(std::numeric_limits<MKL_INT>::max()) / size_t(dim)))
                        throw std::invalid_argument("Invalid RR prefix dimensions");
                    count *= size_t(dim);
                }
                if (count != block.second->data->size())
                    throw std::invalid_argument("RR prefix storage size mismatch");
                for (const auto &value : *block.second->data)
                    if (!std::isfinite(std::abs(value)))
                        throw std::invalid_argument("Nonfinite RR prefix tensor");
            }
    }
}

// Open right bonds remain columns; closing them would sum away RR directions.
template <typename S, typename FL>
std::map<std::pair<S, S>, std::shared_ptr<GTensor<FL>>> prefix_overlap(
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &bra,
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &ket, S vacuum) {
    typedef std::map<std::pair<S, S>, std::shared_ptr<GTensor<FL>>> Blocks;
    if (bra.size() != ket.size())
        throw std::invalid_argument("RR prefix lengths differ");
    validate_prefix(bra);
    validate_prefix(ket);
    Blocks environment;
    auto scalar = std::make_shared<GTensor<FL>>(std::vector<MKL_INT>{1, 1});
    scalar->ref()(0, 0) = FL(1);
    environment[{vacuum, vacuum}] = scalar;
    for (size_t site = 0; site < bra.size(); ++site) {
        if (!bra[site] || !ket[site] ||
            bra[site]->data.size() != ket[site]->data.size())
            throw std::invalid_argument("RR physical bases differ");
        Blocks next;
        for (size_t p = 0; p < bra[site]->data.size(); ++p)
            for (const auto &a : bra[site]->data[p])
                for (const auto &b : ket[site]->data[p]) {
                    const auto &as = a.second->shape, &bs = b.second->shape;
                    if (as[1] != bs[1])
                        throw std::invalid_argument("RR physical block dimensions differ");
                    auto old = environment.find({a.first.first, b.first.first});
                    if (old == environment.end()) continue;
                    if (old->second->shape[0] != as[0] ||
                        old->second->shape[1] != bs[0])
                        throw std::invalid_argument("RR prefix bond dimensions differ");
                    auto &output = next[{a.first.second, b.first.second}];
                    if (!output)
                        output = std::make_shared<GTensor<FL>>(
                            std::vector<MKL_INT>{as[2], bs[2]});
                    if (output->shape[0] != as[2] || output->shape[1] != bs[2])
                        throw std::invalid_argument("Inconsistent RR quantum-sector dimensions");
                    if (!as[0] || !as[1] || !as[2] || !bs[0] || !bs[2]) continue;
                    GTensor<FL> work(std::vector<MKL_INT>{as[0], as[1], bs[2]});
                    GMatrixFunctions<FL>::multiply(
                        old->second->ref(), 0,
                        GMatrix<FL>(b.second->data->data(), bs[0], bs[1] * bs[2]),
                        0, GMatrix<FL>(work.data->data(), as[0], as[1] * bs[2]),
                        FL(1), FL(0));
                    GMatrixFunctions<FL>::multiply(
                        GMatrix<FL>(a.second->data->data(), as[0] * as[1], as[2]),
                        3, GMatrix<FL>(work.data->data(), as[0] * as[1], bs[2]),
                        0, output->ref(), FL(1), FL(1));
                }
        environment = std::move(next);
    }
    return environment;
}

template <typename S, typename FL> struct OpenPrefixSum {
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> tensors;
    std::vector<std::map<S, MKL_INT>> column_offsets;
};

template <typename S, typename FL>
OpenPrefixSum<S, FL> direct_sum_prefixes(
    const std::vector<std::vector<std::shared_ptr<SparseTensor<S, FL>>>> &sources,
    S vacuum) {
    typedef std::map<S, MKL_INT> Dims;
    if (sources.empty() || sources[0].empty())
        throw std::invalid_argument("RR union requires nonempty prefixes");
    const size_t length = sources[0].size();
    std::vector<Dims> totals(length + 1);
    std::vector<std::vector<Dims>> offsets(sources.size(),
                                         std::vector<Dims>(length + 1));
    std::vector<std::vector<MKL_INT>> physical(length);
    totals[0][vacuum] = 1;
    for (size_t m = 0; m < sources.size(); ++m) {
        const auto &chain = sources[m];
        validate_prefix(chain);
        if (chain.size() != length)
            throw std::invalid_argument("RR union prefix lengths differ");
        std::vector<Dims> left(length), right(length);
        for (size_t i = 0; i < length; ++i) {
            if (!m) physical[i].resize(chain[i]->data.size(), -1);
            if (physical[i].size() != chain[i]->data.size())
                throw std::invalid_argument("RR union physical bases differ");
            for (size_t p = 0; p < chain[i]->data.size(); ++p) {
                std::set<std::pair<S, S>> seen;
                for (const auto &block : chain[i]->data[p]) {
                    if (!seen.insert(block.first).second)
                        throw std::invalid_argument("Duplicate RR tensor block");
                    const auto &shape = block.second->shape;
                    if (physical[i][p] < 0) physical[i][p] = shape[1];
                    if (physical[i][p] != shape[1])
                        throw std::invalid_argument("RR union physical dimensions differ");
                    for (int side : {0, 1}) {
                        auto &dims = side ? right[i] : left[i];
                        S q = side ? block.first.second : block.first.first;
                        MKL_INT dim = shape[side ? 2 : 0];
                        auto found = dims.find(q);
                        if (found != dims.end() && found->second != dim)
                            throw std::invalid_argument("Inconsistent RR sector dimension");
                        dims[q] = dim;
                    }
                }
            }
            if (i && left[i] != right[i - 1])
                throw std::invalid_argument("Disconnected RR prefix bonds");
        }
        if (left[0] != totals[0])
            throw std::invalid_argument("RR prefix must start at the scalar vacuum");
        offsets[m][0][vacuum] = 0;
        for (size_t i = 1; i <= length; ++i)
            for (const auto &entry : right[i - 1]) {
                auto &total = totals[i][entry.first];
                offsets[m][i][entry.first] = total;
                if (entry.second > std::numeric_limits<MKL_INT>::max() - total)
                    throw std::overflow_error("RR direct-sum bond exceeds index range");
                total += entry.second;
            }
    }
    OpenPrefixSum<S, FL> result;
    result.tensors.resize(length);
    for (const auto &entry : offsets) result.column_offsets.push_back(entry.back());
    for (size_t i = 0; i < length; ++i) {
        auto output = std::make_shared<SparseTensor<S, FL>>();
        output->data.resize(physical[i].size());
        for (size_t p = 0; p < physical[i].size(); ++p) {
            std::map<std::pair<S, S>, std::shared_ptr<GTensor<FL>>> blocks;
            for (size_t m = 0; m < sources.size(); ++m)
                for (const auto &entry : sources[m][i]->data[p]) {
                    auto &dest = blocks[entry.first];
                    MKL_INT nl = totals[i].at(entry.first.first);
                    MKL_INT nr = totals[i + 1].at(entry.first.second);
                    if (!dest) {
                        if (physical[i][p] && (nl > std::numeric_limits<MKL_INT>::max() /
                            physical[i][p] || (nl * physical[i][p] && nr >
                            std::numeric_limits<MKL_INT>::max() / (nl * physical[i][p]))))
                            throw std::overflow_error("RR direct-sum tensor exceeds index range");
                        dest = std::make_shared<GTensor<FL>>(
                            std::vector<MKL_INT>{nl, physical[i][p], nr});
                    }
                    const auto &shape = entry.second->shape;
                    MKL_INT lo = offsets[m][i].at(entry.first.first);
                    MKL_INT ro = offsets[m][i + 1].at(entry.first.second);
                    for (MKL_INT l = 0; l < shape[0]; ++l)
                        for (MKL_INT v = 0; v < shape[1]; ++v)
                            std::copy_n(entry.second->data->data() +
                                (l * shape[1] + v) * shape[2], shape[2],
                                dest->data->data() + ((l + lo) * shape[1] + v) * nr + ro);
                }
            for (const auto &entry : blocks) output->data[p].push_back(entry);
        }
        result.tensors[i] = output;
    }
    return result;
}

// A single quantum block of a tensor-network bond, never a full-Fock RR table.
template <typename FL> struct ColumnFactor {
    typedef typename GMatrix<FL>::FP FP;
    std::shared_ptr<GTensor<FL>> basis, coordinates, protected_coordinates;
    std::vector<FP> singular_values, protected_singular_values;
    std::vector<FP> column_losses, protected_losses;
    MKL_INT protected_rank = 0;
};

template <typename FL> void validate_columns(const GMatrix<FL> &a) {
    if (a.m < 0 || a.n < 0 || (a.m && a.n && a.data == nullptr))
        throw std::invalid_argument("Invalid RR column matrix");
    for (size_t i = 0; i < a.size(); i++)
        if (!std::isfinite(std::abs(a.data[i])))
            throw std::invalid_argument("Nonfinite RR column matrix");
}

template <typename FL>
std::shared_ptr<GTensor<FL>> column_range(
    const GMatrix<FL> &input, typename GMatrix<FL>::FP abs_tol,
    typename GMatrix<FL>::FP rel_tol, MKL_INT cap,
    std::vector<typename GMatrix<FL>::FP> &singular_values) {
    typedef typename GMatrix<FL>::FP FP;
    const MKL_INT k = std::min(input.m, input.n);
    auto u = std::make_shared<GTensor<FL>>(
        std::vector<MKL_INT>{input.m, k});
    if (k == 0) {
        singular_values.clear();
        return u;
    }
    GTensor<FL> copy(input), vh(std::vector<MKL_INT>{k, input.n});
    GTensor<FP> sigma(std::vector<MKL_INT>{k});
    GMatrixFunctions<FL>::svd(copy.ref(), u->ref(),
                             sigma.ref().flip_dims(), vh.ref());
    singular_values = *sigma.data;
    const FP cutoff = std::max(abs_tol, rel_tol * singular_values[0]);
    MKL_INT rank = 0;
    while (rank < k && singular_values[rank] > cutoff &&
           (cap < 0 || rank < cap))
        ++rank;
    u->truncate_right(rank);
    return u;
}

template <typename FL>
std::shared_ptr<GTensor<FL>> project_columns(const GMatrix<FL> &basis,
                                            const GMatrix<FL> &columns) {
    auto result = std::make_shared<GTensor<FL>>(
        std::vector<MKL_INT>{basis.n, columns.n});
    if (basis.n && columns.n)
        GMatrixFunctions<FL>::multiply(basis, 3, columns, 0, result->ref(),
                                       FL(1), FL(0));
    return result;
}

template <typename FL>
std::vector<typename GMatrix<FL>::FP> column_losses(
    const GMatrix<FL> &basis, const GMatrix<FL> &columns,
    const GMatrix<FL> &coordinates) {
    typedef typename GMatrix<FL>::FP FP;
    GTensor<FL> error(columns);
    if (basis.n && columns.n)
        GMatrixFunctions<FL>::multiply(basis, 0, coordinates, 0, error.ref(),
                                       FL(-1), FL(1));
    std::vector<FP> result(columns.n, FP(0));
    for (MKL_INT j = 0; j < columns.n; j++) {
        FP norm = FP(0);
        for (MKL_INT i = 0; i < columns.m; i++)
            norm = std::hypot(norm, std::abs(error.ref()(i, j)));
        result[j] = norm;
    }
    return result;
}

// Protected directions are kept explicitly; a rank count alone cannot protect them.
template <typename FL>
ColumnFactor<FL> factor_columns(
    const GMatrix<FL> &columns, const RRRankOptions<typename GMatrix<FL>::FP> &opt,
    const GMatrix<FL> &protected_columns, MKL_INT rank_cap = -1) {
    typedef typename GMatrix<FL>::FP FP;
    opt.validate();
    validate_columns(columns);
    validate_columns(protected_columns);
    if (protected_columns.m != columns.m || rank_cap < -1)
        throw std::invalid_argument("RR protected rows or rank cap mismatch");
    ColumnFactor<FL> result;
    auto q0 = column_range(protected_columns, opt.dependency_abs,
                           opt.dependency_rel, -1,
                           result.protected_singular_values);
    result.protected_rank = q0->shape[1];
    if (rank_cap >= 0 && rank_cap < result.protected_rank)
        throw std::invalid_argument("RR rank cap is smaller than protected rank");
    GTensor<FL> complement(columns);
    if (result.protected_rank && columns.n)
        for (int pass = 0; pass < 2; pass++) {
            auto coefficients = project_columns(q0->ref(), complement.ref());
            GMatrixFunctions<FL>::multiply(q0->ref(), 0, coefficients->ref(), 0,
                                           complement.ref(), FL(-1), FL(1));
        }
    auto qp = column_range(
        complement.ref(), std::max(opt.dependency_abs, opt.rr_truncation),
        opt.dependency_rel,
        std::min(columns.m - result.protected_rank,
                 rank_cap < 0 ? columns.m : rank_cap - result.protected_rank),
        result.singular_values);
    if (result.protected_rank && qp->shape[1]) {
        // Normalizing weak SVD directions amplifies roundoff along Q0.
        for (int pass = 0; pass < 2; ++pass) {
            auto coefficients = project_columns(q0->ref(), qp->ref());
            GMatrixFunctions<FL>::multiply(q0->ref(), 0, coefficients->ref(), 0,
                                           qp->ref(), FL(-1), FL(1));
        }
        std::vector<FP> orthogonalization_values;
        const MKL_INT retained = qp->shape[1];
        qp = column_range(qp->ref(), FP(0), FP(0), -1,
                          orthogonalization_values);
        if (qp->shape[1] != retained)
            throw std::runtime_error("RR complement lost rank during reorthogonalization");
    }
    const MKL_INT rank = result.protected_rank + qp->shape[1];
    result.basis = std::make_shared<GTensor<FL>>(
        std::vector<MKL_INT>{columns.m, rank});
    for (MKL_INT i = 0; i < columns.m; i++) {
        for (MKL_INT j = 0; j < result.protected_rank; j++)
            result.basis->ref()(i, j) = q0->ref()(i, j);
        for (MKL_INT j = 0; j < qp->shape[1]; j++)
            result.basis->ref()(i, result.protected_rank + j) = qp->ref()(i, j);
    }
    result.coordinates = project_columns(result.basis->ref(), columns);
    result.protected_coordinates =
        project_columns(result.basis->ref(), protected_columns);
    result.column_losses = column_losses(result.basis->ref(), columns,
                                         result.coordinates->ref());
    result.protected_losses = column_losses(result.basis->ref(), protected_columns,
                                            result.protected_coordinates->ref());
    for (FP loss : result.protected_losses)
        if (loss > opt.protected_loss_tol)
            throw std::runtime_error("RR protected column loss exceeds budget");
    return result;
}

template <typename S, typename FL> struct CanonicalPrefix {
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> tensors;
    std::map<S, std::shared_ptr<GTensor<FL>>> coordinates;
    std::vector<std::map<S, std::vector<typename GMatrix<FL>::FP>>> singular_values;
};

// Only numerical dependency pruning here; protected-space selection is separate.
template <typename S, typename FL>
CanonicalPrefix<S, FL> canonicalize_prefix(
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &source,
    const RRRankOptions<typename GMatrix<FL>::FP> &options) {
    options.validate();
    validate_prefix(source);
    if (source.empty()) throw std::invalid_argument("Empty RR prefix");
    CanonicalPrefix<S, FL> result;
    result.tensors = source;
    result.singular_values.resize(source.size());
    for (size_t site = 0; site < source.size(); ++site) {
        auto input = result.tensors[site];
        auto output = std::make_shared<SparseTensor<S, FL>>();
        output->data.resize(input->data.size());
        std::map<S, std::vector<std::pair<size_t, size_t>>> groups;
        for (size_t p = 0; p < input->data.size(); ++p)
            for (size_t j = 0; j < input->data[p].size(); ++j)
                groups[input->data[p][j].first.second].push_back({p, j});
        std::map<S, std::shared_ptr<GTensor<FL>>> factors;
        for (const auto &group : groups) {
            MKL_INT rows = 0, cols = -1;
            for (const auto &index : group.second) {
                const auto &shape = input->data[index.first][index.second].second->shape;
                if (cols >= 0 && cols != shape[2])
                    throw std::invalid_argument("RR SVD sector dimensions differ");
                cols = shape[2];
                const MKL_INT block_rows = shape[0] * shape[1];
                if (block_rows > std::numeric_limits<MKL_INT>::max() - rows)
                    throw std::overflow_error("RR SVD row count exceeds index range");
                rows += block_rows;
            }
            if (cols && rows > std::numeric_limits<MKL_INT>::max() / cols)
                throw std::overflow_error("RR SVD block exceeds index range");
            GTensor<FL> packed(std::vector<MKL_INT>{rows, cols});
            MKL_INT offset = 0;
            for (const auto &index : group.second) {
                const auto &block = input->data[index.first][index.second].second;
                std::copy(block->data->begin(), block->data->end(),
                          packed.data->begin() + offset * cols);
                offset += block->shape[0] * block->shape[1];
            }
            auto basis = column_range(packed.ref(), options.dependency_abs,
                options.dependency_rel, -1, result.singular_values[site][group.first]);
            factors[group.first] = project_columns(basis->ref(), packed.ref());
            offset = 0;
            const MKL_INT rank = basis->shape[1];
            for (const auto &index : group.second) {
                const auto &block = input->data[index.first][index.second];
                auto shape = block.second->shape;
                shape[2] = rank;
                auto tensor = std::make_shared<GTensor<FL>>(shape);
                std::copy_n(basis->data->begin() + offset * rank,
                            tensor->data->size(), tensor->data->begin());
                output->data[index.first].push_back({block.first, tensor});
                offset += shape[0] * shape[1];
            }
        }
        result.tensors[site] = output;
        if (site + 1 == source.size()) {
            result.coordinates = std::move(factors);
            break;
        }
        auto next = std::make_shared<SparseTensor<S, FL>>();
        next->data.resize(source[site + 1]->data.size());
        for (size_t p = 0; p < next->data.size(); ++p)
            for (const auto &block : source[site + 1]->data[p]) {
                auto found = factors.find(block.first.first);
                if (found == factors.end() ||
                    found->second->shape[1] != block.second->shape[0])
                    throw std::invalid_argument("Disconnected RR SVD prefix");
                const auto &factor = found->second;
                auto shape = block.second->shape;
                shape[0] = factor->shape[0];
                auto tensor = std::make_shared<GTensor<FL>>(shape);
                if (shape[0] && shape[1] && shape[2] && factor->shape[1])
                    GMatrixFunctions<FL>::multiply(factor->ref(), 0,
                        GMatrix<FL>(block.second->data->data(), factor->shape[1], shape[1] * shape[2]),
                        0, GMatrix<FL>(tensor->data->data(), shape[0], shape[1] * shape[2]),
                        FL(1), FL(0));
                next->data[p].push_back({block.first, tensor});
            }
        result.tensors[site + 1] = next;
    }
    return result;
}

template <typename S, typename FL>
std::vector<std::shared_ptr<SparseTensor<S, FL>>> transform_prefix_columns(
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &source,
    const std::map<S, std::shared_ptr<GTensor<FL>>> &maps) {
    validate_prefix(source);
    if (source.empty()) throw std::invalid_argument("Empty RR prefix");
    auto result = source;
    auto output = std::make_shared<SparseTensor<S, FL>>();
    output->data.resize(source.back()->data.size());
    for (size_t p = 0; p < output->data.size(); ++p)
        for (const auto &block : source.back()->data[p]) {
            auto found = maps.find(block.first.second);
            if (found == maps.end() || !found->second || found->second->shape.size() != 2 ||
                found->second->shape[0] != block.second->shape[2])
                throw std::invalid_argument("RR terminal map dimensions differ");
            validate_columns(found->second->ref());
            auto shape = block.second->shape;
            const MKL_INT old_rank = shape[2];
            shape[2] = found->second->shape[1];
            auto tensor = std::make_shared<GTensor<FL>>(shape);
            if (shape[0] && shape[1] && shape[2] && old_rank)
                GMatrixFunctions<FL>::multiply(
                    GMatrix<FL>(block.second->data->data(), shape[0] * shape[1], old_rank),
                    0, found->second->ref(), 0,
                    GMatrix<FL>(tensor->data->data(), shape[0] * shape[1], shape[2]),
                    FL(1), FL(0));
            output->data[p].push_back({block.first, tensor});
        }
    result.back() = output;
    return result;
}

// Factor the residual network itself, avoiding cancellation in ||B||^2-||W^dag B||^2.
template <typename S, typename FL>
std::map<S, std::vector<typename GMatrix<FL>::FP>> prefix_projection_losses(
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &basis,
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &source,
    S vacuum) {
    typedef typename GMatrix<FL>::FP FP;
    auto overlaps = prefix_overlap(basis, source, vacuum);
    auto sum = direct_sum_prefixes<S, FL>({basis, source}, vacuum);
    std::map<S, MKL_INT> ranks, source_ranks;
    for (const auto &sector : basis.back()->data)
        for (const auto &block : sector) ranks[block.first.second] = block.second->shape[2];
    for (const auto &sector : source.back()->data)
        for (const auto &block : sector) source_ranks[block.first.second] = block.second->shape[2];
    std::map<S, std::shared_ptr<GTensor<FL>>> maps;
    for (const auto &sector : sum.tensors.back()->data)
        for (const auto &block : sector) {
            const S q = block.first.second;
            if (maps.count(q)) continue;
            auto map = std::make_shared<GTensor<FL>>(
                std::vector<MKL_INT>{block.second->shape[2], source_ranks[q]});
            auto found = overlaps.find({q, q});
            if (found != overlaps.end())
                for (MKL_INT i = 0; i < ranks[q]; ++i)
                    for (MKL_INT j = 0; j < source_ranks[q]; ++j)
                        map->ref()(i, j) = found->second->ref()(i, j);
            for (MKL_INT j = 0; j < source_ranks[q]; ++j)
                map->ref()(ranks[q] + j, j) = FL(-1);
            maps[q] = map;
        }
    RRRankOptions<FP> exact;
    exact.dependency_abs = exact.dependency_rel = FP(0);
    auto residual = canonicalize_prefix(transform_prefix_columns(sum.tensors, maps), exact);
    std::map<S, std::vector<FP>> losses;
    for (const auto &sector : source_ranks) {
        auto &values = losses[sector.first];
        values.assign(sector.second, FP(0));
        const auto &coordinates = residual.coordinates.at(sector.first);
        for (MKL_INT i = 0; i < coordinates->shape[0]; ++i)
            for (MKL_INT j = 0; j < sector.second; ++j)
                values[j] = std::hypot(values[j], std::abs(coordinates->ref()(i, j)));
    }
    return losses;
}

template <typename S, typename FL> struct MergedPrefix {
    typedef typename GMatrix<FL>::FP FP;
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> tensors;
    std::vector<std::map<S, std::shared_ptr<GTensor<FL>>>> source_coordinates;
    std::vector<std::map<S, std::vector<FP>>> source_losses;
    std::map<S, MKL_INT> protected_ranks;
};

template <typename S, typename FL>
MergedPrefix<S, FL> merge_prefixes(
    const std::vector<std::vector<std::shared_ptr<SparseTensor<S, FL>>>> &candidates,
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &protected_prefix,
    S vacuum, const RRRankOptions<typename GMatrix<FL>::FP> &options,
    const std::map<S, MKL_INT> &rank_caps = {}) {
    typedef typename GMatrix<FL>::FP FP;
    options.validate();
    if (candidates.empty() || protected_prefix.empty())
        throw std::invalid_argument("RR merge requires candidates and a protected reference");
    auto sources = candidates;
    sources.push_back(protected_prefix);
    auto sum = direct_sum_prefixes(sources, vacuum);
    auto common = canonicalize_prefix(sum.tensors, options);
    auto reference_losses = prefix_projection_losses(common.tensors, protected_prefix, vacuum);
    for (const auto &sector : reference_losses)
        for (FP loss : sector.second)
            if (loss > options.protected_loss_tol)
                throw std::runtime_error("RR intermediate dependency pruning lost a protected direction");
    std::vector<std::map<std::pair<S, S>, std::shared_ptr<GTensor<FL>>>> overlaps;
    for (const auto &source : sources)
        overlaps.push_back(prefix_overlap(common.tensors, source, vacuum));
    std::map<S, std::shared_ptr<GTensor<FL>>> rotations;
    MergedPrefix<S, FL> result;
    for (const auto &sector : common.coordinates) {
        const S q = sector.first;
        const MKL_INT rows = sector.second->shape[0];
        MKL_INT cols = 0;
        for (size_t m = 0; m < candidates.size(); ++m) {
            auto found = overlaps[m].find({q, q});
            if (found != overlaps[m].end()) cols += found->second->shape[1];
        }
        GTensor<FL> columns(std::vector<MKL_INT>{rows, cols});
        MKL_INT offset = 0;
        for (size_t m = 0; m < candidates.size(); ++m) {
            auto found = overlaps[m].find({q, q});
            if (found == overlaps[m].end()) continue;
            for (MKL_INT i = 0; i < rows; ++i)
                for (MKL_INT j = 0; j < found->second->shape[1]; ++j)
                    columns.ref()(i, offset + j) = found->second->ref()(i, j);
            offset += found->second->shape[1];
        }
        GTensor<FL> empty_reference(std::vector<MKL_INT>{rows, 0});
        auto reference = overlaps.back().find({q, q});
        auto cap = rank_caps.find(q);
        auto factor = factor_columns(columns.ref(), options,
            reference == overlaps.back().end() ? empty_reference.ref() : reference->second->ref(),
            cap == rank_caps.end() ? -1 : cap->second);
        rotations[q] = factor.basis;
        result.protected_ranks[q] = factor.protected_rank;
    }
    for (const auto &cap : rank_caps)
        if (!rotations.count(cap.first))
            throw std::invalid_argument("RR rank cap names an absent quantum sector");
    result.tensors = transform_prefix_columns(common.tensors, rotations);
    for (const auto &source : sources) {
        auto global = prefix_overlap(result.tensors, source, vacuum);
        std::map<S, std::shared_ptr<GTensor<FL>>> maps;
        for (const auto &entry : global)
            if (entry.first.first == entry.first.second) maps[entry.first.first] = entry.second;
        result.source_coordinates.push_back(maps);
        result.source_losses.push_back(prefix_projection_losses(result.tensors, source, vacuum));
    }
    for (const auto &sector : result.source_losses.back())
        for (FP loss : sector.second)
            if (loss > options.protected_loss_tol)
                throw std::runtime_error("RR merged reference exceeds its global loss budget");
    return result;
}

template <typename S, typename FL> struct EndpointSupport {
    typedef typename GMatrix<FL>::FP FP;
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> tensors;
    std::map<S, std::vector<FP>> singular_values;
    std::map<S, FP> discarded_norms;
    std::vector<S> endpoint_quanta;
    std::vector<std::shared_ptr<GTensor<FL>>> endpoint_coefficients;
};

// Requires an S (right-fused) single-root endpoint and an isometric internal prefix.
template <typename S, typename FL>
EndpointSupport<S, FL> extract_endpoint_support(
    const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &prefix,
    const std::shared_ptr<SparseMatrix<S, FL>> &endpoint, S vacuum,
    const RRRankOptions<typename GMatrix<FL>::FP> &options) {
    typedef typename GMatrix<FL>::FP FP;
    options.validate();
    validate_prefix(prefix);
    if (prefix.empty() || !endpoint || !endpoint->info || !endpoint->info->is_wavefunction ||
        !endpoint->info->n || !std::isfinite(std::abs(endpoint->factor)))
        throw std::invalid_argument("RR extraction requires a nonempty native wavefunction endpoint");
    auto gram = prefix_overlap(prefix, prefix, vacuum);
    for (const auto &sector : gram)
        for (MKL_INT i = 0; i < sector.second->shape[0]; ++i)
            for (MKL_INT j = 0; j < sector.second->shape[1]; ++j)
                if (std::abs(sector.second->ref()(i, j) -
                    FL(sector.first.first == sector.first.second && i == j)) > FP(1E-10))
                    throw std::invalid_argument("RR extraction prefix is not isometric");
    for (int i = 0; i < endpoint->info->n; ++i) {
        validate_columns((*endpoint)[i]);
        S q = endpoint->info->quanta[i].get_bra(endpoint->info->delta_quantum);
        auto found = gram.find({q, q});
        if (found == gram.end() || found->second->shape[0] != endpoint->info->n_states_bra[i] ||
            !endpoint->info->n_states_bra[i] || !endpoint->info->n_states_ket[i])
            throw std::invalid_argument("RR right-fused endpoint/internal sector mismatch");
    }
    std::vector<S> quanta;
    std::vector<std::shared_ptr<GTensor<FL>>> left, right;
    std::vector<std::shared_ptr<GTensor<FP>>> sigma;
    endpoint->right_svd(quanta, left, sigma, right, 0, FP(0));
    EndpointSupport<S, FL> result;
    std::map<S, std::shared_ptr<GTensor<FL>>> rotations;
    const FP scale = std::abs(endpoint->factor);
    for (size_t i = 0; i < quanta.size(); ++i) {
        auto &values = result.singular_values[quanta[i]];
        for (FP value : *sigma[i]->data) values.push_back(scale * value);
        const FP cutoff = std::max(options.extraction_abs,
            options.extraction_rel * (values.empty() ? FP(0) : values[0]));
        MKL_INT rank = 0;
        while (rank < static_cast<MKL_INT>(values.size()) && values[rank] > cutoff) ++rank;
        FP loss = 0;
        for (size_t j = rank; j < values.size(); ++j) loss = std::hypot(loss, values[j]);
        result.discarded_norms[quanta[i]] = loss;
        left[i]->truncate_right(rank);
        rotations[quanta[i]] = left[i];
    }
    for (const auto &sector : gram)
        if (sector.first.first == sector.first.second && !rotations.count(sector.first.first))
            rotations[sector.first.first] = std::make_shared<GTensor<FL>>(
                std::vector<MKL_INT>{sector.second->shape[0], 0});
    for (int i = 0; i < endpoint->info->n; ++i) {
        const S packed = endpoint->info->quanta[i];
        const S q = packed.get_bra(endpoint->info->delta_quantum);
        size_t iq = std::lower_bound(quanta.begin(), quanta.end(), q) - quanta.begin();
        right[i]->truncate_left(rotations.at(q)->shape[1]);
        for (MKL_INT r = 0; r < right[i]->shape[0]; ++r)
            for (MKL_INT c = 0; c < right[i]->shape[1]; ++c)
                right[i]->ref()(r, c) *= endpoint->factor * sigma[iq]->data->at(r);
        result.endpoint_quanta.push_back(packed);
        result.endpoint_coefficients.push_back(right[i]);
    }
    result.tensors = transform_prefix_columns(prefix, rotations);
    return result;
}

template <typename S, typename FL>
EndpointSupport<S, FL> extract_mps_support(
    const std::shared_ptr<MPS<S, FL>> &source, int root, const std::string &work_tag,
    const RRRankOptions<typename GMatrix<FL>::FP> &options) {
    options.validate();
    if (!source || !source->info || source->n_sites < 2 || source->center < 0 ||
        source->center >= source->n_sites || source->canonical_form.size() != size_t(source->n_sites) ||
        work_tag.empty() ||
        work_tag.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
            != std::string::npos)
        throw std::invalid_argument("Invalid RR source or private working tag");
    auto multi = std::dynamic_pointer_cast<MultiMPS<S, FL>>(source);
    if (root < 0 || root >= (multi ? multi->nroots : 1))
        throw std::invalid_argument("RR source root index out of range");
    if (multi) {
        auto info = std::dynamic_pointer_cast<MultiMPSInfo<S>>(source->info);
        if (!info || info->targets.size() != 1)
            throw std::invalid_argument("RR extraction requires one total quantum target");
    }
    for (const std::string &tag : {work_tag, work_tag + ".single"}) {
        if (tag == source->info->tag)
            throw std::invalid_argument("RR working tag aliases its source");
        auto info = source->info->deep_copy();
        info->tag = tag;
        auto probe = std::make_shared<MPS<S, FL>>(info);
        for (int i = -1; i < source->n_sites; ++i)
            if (Parsing::file_exists(probe->get_filename(i)))
                throw std::invalid_argument("RR working checkpoint already exists");
        for (int i = 0; i <= source->n_sites; ++i)
            if (Parsing::file_exists(info->get_filename(true, i)) ||
                Parsing::file_exists(info->get_filename(false, i)))
                throw std::invalid_argument("RR working bond data already exists");
        if (multi) {
            auto probe_multi = std::make_shared<MultiMPS<S, FL>>(
                std::dynamic_pointer_cast<MultiMPSInfo<S>>(info));
            for (int i = 0; i < multi->nroots; ++i)
                if (Parsing::file_exists(probe_multi->get_wfn_filename(i)))
                    throw std::invalid_argument("RR working root data already exists");
        }
    }
    std::shared_ptr<MPS<S, FL>> copy;
    if (multi) copy = multi->extract(root, work_tag)->make_single(work_tag + ".single");
    else copy = source->deep_copy(work_tag);
    // Completed two-site sweeps can already have separated boundary tensors.
    if (copy->dot == 2) {
        if (copy->canonical_form[0] == 'C' && copy->canonical_form[1] == 'R' &&
            copy->tensors[1] != nullptr) {
            copy->canonical_form[0] = 'K';
            copy->center = 0;
            copy->dot = 1;
        } else if (copy->canonical_form.back() == 'C' &&
                   copy->canonical_form[copy->n_sites - 2] == 'L') {
            copy->canonical_form.back() = 'S';
            copy->center = copy->n_sites - 1;
            copy->dot = 1;
        }
    }
    copy->info->load_mutable();
    copy->info->bond_dim = 0; // Native split uses zero for an unlimited bond.
    for (int i = 0; i < copy->n_sites; ++i)
        if (copy->tensors[i]) {
            copy->load_tensor(i);
            auto matrix = copy->tensors[i];
            if (!std::isfinite(std::abs(matrix->factor)))
                throw std::invalid_argument("Nonfinite RR source matrix factor");
            if (matrix->factor != FL(1)) {
                for (size_t j = 0; j < matrix->total_memory; ++j)
                    matrix->data[j] *= matrix->factor;
                matrix->factor = FL(1);
                copy->save_tensor(i);
            }
            copy->unload_tensor(i);
        }
    auto cg = std::make_shared<CG<S>>();
    while (copy->center < copy->n_sites - 1) {
        const char marker = copy->canonical_form[copy->center];
        if (marker != 'K' && marker != 'S' && !(marker == 'C' && copy->dot == 2))
            throw std::invalid_argument("Unsupported RR source canonical center");
        copy->move_right(cg);
        copy->dot = 1;
    }
    copy->dot = 1;
    copy->info->save_mutable();
    if (copy->canonical_form.back() == 'K') copy->flip_fused_form(copy->center, cg);
    if (copy->canonical_form.back() != 'S')
        throw std::invalid_argument("RR extraction endpoint is not right-fused");
    copy->save_data();
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> prefix;
    for (int i = 0; i < copy->n_sites - 1; ++i) {
        if (copy->canonical_form[i] != 'L')
            throw std::invalid_argument("RR extraction prefix is not left-canonical");
        prefix.push_back(UnfusedMPS<S, FL>::forward_mps_tensor(i, copy));
    }
    copy->load_tensor(copy->center);
    try {
        auto result = extract_endpoint_support(prefix, copy->tensors[copy->center],
                                               copy->info->vacuum, options);
        copy->unload_tensor(copy->center);
        copy->info->deallocate_mutable();
        return result;
    } catch (...) {
        copy->unload_tensor(copy->center);
        copy->info->deallocate_mutable();
        throw;
    }
}

} // namespace rr_detail

struct RRSpaceIdentity {
    std::string orbital_basis_id, parent_integral_id, projector_id, native_build_id;
    std::vector<int> internal_spinor_ids;
    int n_elec = -1;

    void validate(size_t n_sites) const {
        if (orbital_basis_id.empty() || parent_integral_id.empty() ||
            projector_id.empty() || native_build_id.empty() || n_elec < 0 ||
            internal_spinor_ids.size() != n_sites)
            throw std::invalid_argument("Incomplete RR space identity");
        std::set<int> seen;
        for (int i : internal_spinor_ids)
            if (i < 0 || !seen.insert(i).second)
                throw std::invalid_argument("Invalid RR internal spinor order");
    }
    bool operator==(const RRSpaceIdentity &other) const {
        return orbital_basis_id == other.orbital_basis_id &&
            parent_integral_id == other.parent_integral_id && projector_id == other.projector_id &&
            native_build_id == other.native_build_id && n_elec == other.n_elec &&
            internal_spinor_ids == other.internal_spinor_ids;
    }
};

template <typename S, typename FL> struct RRSourceRecord {
    typedef typename GMatrix<FL>::FP FP;
    std::string source_id;
    int root_index = 0;
    bool protected_source = false;
    // Columns belong to this identified input space; they are not physical roots.
    std::string column_basis_id;
    FP prior_state_error_bound = FP(0);
    std::map<S, std::shared_ptr<GTensor<FL>>> maps;
    std::map<S, std::vector<FP>> projection_losses;
    std::map<S, std::vector<FP>> schmidt_singular_values;
    std::map<S, FP> extraction_discarded_norms;
    std::vector<S> endpoint_quanta;
    std::vector<std::shared_ptr<GTensor<FL>>> endpoint_coefficients;
};

template <typename S, typename FL> struct RenormalizedResidueSpace {
    static_assert(std::is_same<S, SGF>::value && std::is_same<FL, std::complex<double>>::value,
                  "The initial RR space supports native SGF complex128 only");
    typedef typename GMatrix<FL>::FP FP;
    S vacuum, target;
    RRSpaceIdentity identity;
    std::vector<std::shared_ptr<StateInfo<S>>> physical_basis, bond_basis;
    std::vector<std::shared_ptr<SparseTensor<S, FL>>> tensors;
    std::vector<RRSourceRecord<S, FL>> sources;

    RenormalizedResidueSpace(
        const std::vector<std::shared_ptr<SparseTensor<S, FL>>> &prefix,
        const std::vector<std::shared_ptr<StateInfo<S>>> &basis,
        S vacuum, S target, const RRSpaceIdentity &identity)
        : vacuum(vacuum), target(target), identity(identity) {
        rr_detail::validate_prefix(prefix);
        if (prefix.empty() || prefix.size() != basis.size())
            throw std::invalid_argument("RR physical basis length differs from prefix");
        identity.validate(prefix.size());
        for (const auto &site : prefix) {
            auto copy = std::make_shared<SparseTensor<S, FL>>();
            copy->data.resize(site->data.size());
            for (size_t p = 0; p < site->data.size(); ++p)
                for (const auto &block : site->data[p]) {
                    auto tensor = std::make_shared<GTensor<FL>>(block.second->shape);
                    *tensor->data = *block.second->data;
                    copy->data[p].push_back({block.first, tensor});
                }
            tensors.push_back(copy);
        }
        for (const auto &site : basis) {
            if (!site || site->n <= 0 || !site->quanta || !site->n_states)
                throw std::invalid_argument("Invalid RR physical StateInfo");
            physical_basis.push_back(std::make_shared<StateInfo<S>>(site->deep_copy()));
        }
        auto dimensions = collect_dimensions();
        for (const auto &bond : dimensions) {
            auto info = std::make_shared<StateInfo<S>>();
            if (bond.size() > size_t(std::numeric_limits<int>::max()))
                throw std::overflow_error("RR quantum sector count exceeds StateInfo range");
            info->allocate(static_cast<int>(bond.size()));
            int i = 0;
            for (const auto &sector : bond) {
                info->quanta[i] = sector.first;
                info->n_states[i++] = static_cast<ubond_t>(sector.second);
                info->n_states_total += sector.second;
            }
            bond_basis.push_back(info);
        }
        validate();
    }

    std::vector<std::map<S, MKL_INT>> collect_dimensions() const {
        rr_detail::validate_prefix(tensors);
        if (tensors.empty() || tensors.size() != physical_basis.size())
            throw std::invalid_argument("Invalid RR physical layout");
        std::vector<std::map<S, MKL_INT>> dimensions(tensors.size() + 1);
        dimensions[0][vacuum] = 1;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto &basis = physical_basis[i];
            if (!basis || basis->n <= 0 || !basis->quanta || !basis->n_states ||
                tensors[i]->data.size() != size_t(basis->n))
                throw std::invalid_argument("RR tensor/physical StateInfo mismatch");
            std::map<S, MKL_INT> left;
            total_bond_t total = 0;
            for (int p = 0; p < basis->n; ++p) {
                if (!basis->n_states[p] || (p && !(basis->quanta[p - 1] < basis->quanta[p])))
                    throw std::invalid_argument("Invalid RR physical quantum sectors");
                total += basis->n_states[p];
                std::set<std::pair<S, S>> seen;
                for (const auto &block : tensors[i]->data[p]) {
                    const auto &shape = block.second->shape;
                    if (!seen.insert(block.first).second ||
                        block.first.first + basis->quanta[p] != block.first.second ||
                        shape[1] != basis->n_states[p])
                        throw std::invalid_argument("RR physical charge or multiplicity mismatch");
                    for (int side : {0, 1}) {
                        const S q = side ? block.first.second : block.first.first;
                        const MKL_INT dim = shape[side ? 2 : 0];
                        if (uint64_t(dim) > std::numeric_limits<ubond_t>::max())
                            throw std::overflow_error("RR bond exceeds native ubond_t range");
                        auto &dims = side ? dimensions[i + 1] : left;
                        auto found = dims.find(q);
                        if (found != dims.end() && found->second != dim)
                            throw std::invalid_argument("Inconsistent RR bond sector");
                        dims[q] = dim;
                    }
                }
            }
            if (total != basis->n_states_total || left != dimensions[i])
                throw std::invalid_argument("RR physical count or neighboring bond mismatch");
        }
        return dimensions;
    }

    void validate(FP isometry_tol = FP(1E-10)) const {
        if (!std::isfinite(isometry_tol) || isometry_tol <= FP(0))
            throw std::invalid_argument("Invalid RR isometry tolerance");
        identity.validate(tensors.size());
        if (vacuum != S(0, 0) || target.n() != identity.n_elec || target != S(identity.n_elec, 0))
            throw std::invalid_argument("RR quantum target differs from its C1 identity");
        auto dimensions = collect_dimensions();
        if (bond_basis.size() != dimensions.size())
            throw std::invalid_argument("RR bond StateInfo count mismatch");
        for (size_t i = 0; i < dimensions.size(); ++i) {
            const auto &info = bond_basis[i];
            if (!info || size_t(info->n) != dimensions[i].size() ||
                (info->n && (!info->quanta || !info->n_states)))
                throw std::invalid_argument("RR bond StateInfo sector count mismatch");
            int j = 0;
            total_bond_t total = 0;
            for (const auto &sector : dimensions[i]) {
                if (info->quanta[j] != sector.first || info->n_states[j] != sector.second)
                    throw std::invalid_argument("RR bond StateInfo differs from tensor");
                total += info->n_states[j++];
            }
            if (total != info->n_states_total)
                throw std::invalid_argument("RR bond StateInfo total mismatch");
        }
        auto gram = rr_detail::prefix_overlap(tensors, tensors, vacuum);
        for (const auto &sector : gram)
            for (MKL_INT i = 0; i < sector.second->shape[0]; ++i)
                for (MKL_INT j = 0; j < sector.second->shape[1]; ++j)
                    if (std::abs(sector.second->ref()(i, j) -
                        FL(sector.first.first == sector.first.second && i == j)) > isometry_tol)
                        throw std::invalid_argument("RR prefix is not an isometry");
        std::set<std::pair<std::string, int>> source_keys;
        for (const auto &source : sources) {
            if (source.source_id.empty() || source.root_index < 0 ||
                !source_keys.insert({source.source_id, source.root_index}).second ||
                !std::isfinite(source.prior_state_error_bound) || source.prior_state_error_bound < FP(0) ||
                source.maps.empty() || source.maps.size() != source.projection_losses.size() ||
                source.endpoint_quanta.size() != source.endpoint_coefficients.size())
                throw std::invalid_argument("Invalid RR source record");
            for (const auto &entry : source.maps) {
                auto dim = dimensions.back().find(entry.first);
                auto loss = source.projection_losses.find(entry.first);
                if (!entry.second || !entry.second->data || entry.second->shape.size() != 2 ||
                    dim == dimensions.back().end() || entry.second->shape[0] != dim->second ||
                    entry.second->shape[1] < 0 || loss == source.projection_losses.end() ||
                    loss->second.size() != size_t(entry.second->shape[1]) ||
                    entry.second->data->size() != size_t(entry.second->shape[0]) * size_t(entry.second->shape[1]))
                    throw std::invalid_argument("RR source map/loss dimensions differ");
                rr_detail::validate_columns(entry.second->ref());
                for (FP value : loss->second)
                    if (!std::isfinite(value) || value < 0)
                        throw std::invalid_argument("Invalid RR source projection loss");
            }
            std::set<S> endpoint_keys;
            if (source.schmidt_singular_values.size() != source.extraction_discarded_norms.size())
                throw std::invalid_argument("RR extraction diagnostics differ");
            for (const auto &entry : source.schmidt_singular_values) {
                auto loss = source.extraction_discarded_norms.find(entry.first);
                if (loss == source.extraction_discarded_norms.end() ||
                    !std::isfinite(loss->second) || loss->second < FP(0))
                    throw std::invalid_argument("Invalid RR extraction loss");
                FP previous = std::numeric_limits<FP>::infinity();
                for (FP value : entry.second) {
                    if (!std::isfinite(value) || value < FP(0) || value > previous)
                        throw std::invalid_argument("Invalid RR Schmidt singular values");
                    previous = value;
                }
            }
            for (size_t i = 0; i < source.endpoint_quanta.size(); ++i) {
                const S packed = source.endpoint_quanta[i];
                auto map = source.maps.find(packed.get_bra(target));
                const auto &matrix = source.endpoint_coefficients[i];
                if (!endpoint_keys.insert(packed).second || map == source.maps.end() ||
                    !matrix || !matrix->data || matrix->shape.size() != 2 ||
                    matrix->shape[0] != map->second->shape[1] || matrix->shape[1] < 0 ||
                    matrix->data->size() != size_t(matrix->shape[0]) * size_t(matrix->shape[1]))
                    throw std::invalid_argument("RR source endpoint dimensions differ");
                rr_detail::validate_columns(matrix->ref());
            }
        }
    }

    void add_source(const RRSourceRecord<S, FL> &record) {
        RRSourceRecord<S, FL> copy = record;
        auto clone = [](const std::shared_ptr<GTensor<FL>> &matrix) {
            if (!matrix || !matrix->data || matrix->shape.size() != 2)
                throw std::invalid_argument("Invalid RR source matrix");
            auto result = std::make_shared<GTensor<FL>>(matrix->shape);
            *result->data = *matrix->data;
            return result;
        };
        for (auto &entry : copy.maps) entry.second = clone(entry.second);
        for (auto &matrix : copy.endpoint_coefficients) matrix = clone(matrix);
        sources.push_back(copy);
        try { validate(); }
        catch (...) { sources.pop_back(); throw; }
    }

    static std::shared_ptr<RenormalizedResidueSpace> extract(
        const std::shared_ptr<MPS<S, FL>> &mps, const RRSpaceIdentity &identity,
        const std::string &source_id, const std::string &work_tag,
        const RRRankOptions<FP> &options) {
        return extract_many({mps}, identity, source_id, work_tag, options);
    }

    static std::shared_ptr<RenormalizedResidueSpace> extract_many(
        const std::vector<std::shared_ptr<MPS<S, FL>>> &states, const RRSpaceIdentity &identity,
        const std::string &source_id, const std::string &work_tag,
        const RRRankOptions<FP> &options) {
        if (states.empty() || states.size() > size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("RR extraction requires a nonempty source list");
        const auto &mps = states.front();
        if (!mps || !mps->info || mps->n_sites < 2 ||
            mps->info->basis.size() != size_t(mps->n_sites) ||
            source_id.empty() || options.rr_truncation != FP(0))
            throw std::invalid_argument("RR extraction requires a source identity and no intentional merge truncation");
        identity.validate(mps->n_sites - 1);
        auto multi = std::dynamic_pointer_cast<MultiMPS<S, FL>>(mps);
        for (const auto &state : states) {
            if (!state || !state->info || state->n_sites != mps->n_sites ||
                state->info->basis.size() != mps->info->basis.size() ||
                state->info->vacuum != mps->info->vacuum ||
                (states.size() > 1 && (state->get_type() & MPSTypes::MultiWfn)) ||
                (states.size() > 1 && state->info->target != mps->info->target))
                throw std::invalid_argument("RR SS list has incompatible targets or representations");
            for (size_t i = 0; i < mps->info->basis.size(); ++i) {
                const auto &a = state->info->basis[i], &b = mps->info->basis[i];
                if (!a || !b || a->n != b->n)
                    throw std::invalid_argument("RR SS list has incompatible physical bases");
                for (int j = 0; j < a->n; ++j)
                    if (a->quanta[j] != b->quanta[j] || a->n_states[j] != b->n_states[j])
                        throw std::invalid_argument("RR SS list has incompatible physical bases");
            }
        }
        const int nroots = states.size() == 1 ? (multi ? multi->nroots : 1) : int(states.size());
        if (nroots <= 0) throw std::invalid_argument("RR source has no roots");
        std::vector<rr_detail::EndpointSupport<S, FL>> supports;
        std::vector<std::vector<std::shared_ptr<SparseTensor<S, FL>>>> prefixes;
        for (int root = 0; root < nroots; ++root) {
            supports.push_back(rr_detail::extract_mps_support(states.size() == 1 ? mps : states[root],
                states.size() == 1 ? root : 0,
                work_tag + ".root" + std::to_string(root), options));
            prefixes.push_back(supports.back().tensors);
        }
        auto sum = rr_detail::direct_sum_prefixes(prefixes, mps->info->vacuum);
        auto common = rr_detail::canonicalize_prefix(sum.tensors, options);
        std::vector<std::shared_ptr<StateInfo<S>>> basis(mps->info->basis.begin(), mps->info->basis.end() - 1);
        S target = mps->info->target;
        if (multi) target = std::dynamic_pointer_cast<MultiMPSInfo<S>>(mps->info)->targets.at(0);
        auto result = std::make_shared<RenormalizedResidueSpace>(common.tensors, basis,
            mps->info->vacuum, target, identity);
        for (int root = 0; root < nroots; ++root) {
            RRSourceRecord<S, FL> record;
            record.source_id = source_id;
            record.root_index = root;
            record.column_basis_id = source_id + ":schmidt:" + std::to_string(root);
            auto overlaps = rr_detail::prefix_overlap(result->tensors, prefixes[root], result->vacuum);
            auto losses = rr_detail::prefix_projection_losses(result->tensors, prefixes[root], result->vacuum);
            for (const auto &entry : overlaps)
                if (entry.first.first == entry.first.second) {
                    record.maps[entry.first.first] = entry.second;
                    record.projection_losses[entry.first.first] = losses.at(entry.first.first);
                }
            record.endpoint_quanta = supports[root].endpoint_quanta;
            record.endpoint_coefficients = supports[root].endpoint_coefficients;
            record.schmidt_singular_values = supports[root].singular_values;
            record.extraction_discarded_norms = supports[root].discarded_norms;
            for (const auto &entry : supports[root].discarded_norms)
                record.prior_state_error_bound = std::hypot(record.prior_state_error_bound, entry.second);
            result->sources.push_back(std::move(record));
        }
        result->validate();
        return result;
    }

    void require_compatible(const RenormalizedResidueSpace &other) const {
        if (!(identity == other.identity) || vacuum != other.vacuum || target != other.target ||
            physical_basis.size() != other.physical_basis.size())
            throw std::invalid_argument("Incompatible RR identities or quantum targets");
        validate(); other.validate();
        for (size_t i = 0; i < physical_basis.size(); ++i) {
            const auto &a = physical_basis[i], &b = other.physical_basis[i];
            if (a->n != b->n) throw std::invalid_argument("RR physical bases differ");
            for (int j = 0; j < a->n; ++j)
                if (a->quanta[j] != b->quanta[j] || a->n_states[j] != b->n_states[j])
                    throw std::invalid_argument("RR physical bases differ");
        }
    }

    FP state_error_bound(const RRSourceRecord<S, FL> &source) const {
        FP bound = 0;
        for (size_t i = 0; i < source.endpoint_quanta.size(); ++i) {
            const auto &matrix = source.endpoint_coefficients[i];
            const auto &losses = source.projection_losses.at(source.endpoint_quanta[i].get_bra(target));
            FP block = 0;
            for (MKL_INT row = 0; row < matrix->shape[0]; ++row) {
                FP norm = 0;
                for (MKL_INT col = 0; col < matrix->shape[1]; ++col)
                    norm = std::hypot(norm, std::abs(matrix->ref()(row, col)));
                block += losses.at(row) * norm;
            }
            bound = std::hypot(bound, block);
        }
        return source.prior_state_error_bound + bound;
    }

    static std::shared_ptr<RenormalizedResidueSpace> merge(
        const std::vector<std::shared_ptr<RenormalizedResidueSpace>> &models,
        const std::shared_ptr<RenormalizedResidueSpace> &reference,
        const std::vector<std::string> &input_basis_ids, const RRRankOptions<FP> &options,
        const std::map<S, MKL_INT> &rank_caps = {}) {
        if (models.empty() || !reference || input_basis_ids.size() != models.size() + 1)
            throw std::invalid_argument("RR merge requires models, a reference and all input basis identities");
        reference->validate();
        std::set<std::string> ids;
        for (size_t i = 0; i < input_basis_ids.size(); ++i)
            if (input_basis_ids[i].empty() || (i < models.size() && !ids.insert(input_basis_ids[i]).second))
                throw std::invalid_argument("RR merge input basis identities must be distinct");
        const auto &boundary = reference->bond_basis.back();
        for (int i = 0; i < boundary->n; ++i)
            if (boundary->n_states[i] && boundary->quanta[i] != reference->target)
                throw std::invalid_argument("RR protected reference must have external vacuum only");
        if (reference->sources.empty())
            throw std::invalid_argument("RR protected reference has no root provenance");
        std::vector<std::vector<std::shared_ptr<SparseTensor<S, FL>>>> prefixes;
        for (const auto &model : models) {
            if (!model) throw std::invalid_argument("Null RR input model");
            reference->require_compatible(*model);
            prefixes.push_back(model->tensors);
        }
        auto combined = rr_detail::merge_prefixes(prefixes, reference->tensors,
            reference->vacuum, options, rank_caps);
        auto result = std::make_shared<RenormalizedResidueSpace>(combined.tensors,
            reference->physical_basis, reference->vacuum, reference->target, reference->identity);
        auto inputs = models;
        inputs.push_back(reference);
        for (size_t m = 0; m < inputs.size(); ++m)
            for (const auto &old : inputs[m]->sources) {
                RRSourceRecord<S, FL> record = old;
                record.source_id = (m == models.size() ? "reference:" : "model:") + input_basis_ids[m] + ":" + old.source_id;
                record.column_basis_id = input_basis_ids[m];
                record.protected_source = m == models.size();
                record.prior_state_error_bound = inputs[m]->state_error_bound(old);
                record.maps = combined.source_coordinates[m];
                record.projection_losses.clear();
                for (const auto &entry : record.maps)
                    record.projection_losses[entry.first] = combined.source_losses[m].at(entry.first);
                record.endpoint_coefficients.clear();
                for (size_t i = 0; i < old.endpoint_quanta.size(); ++i) {
                    const S q = old.endpoint_quanta[i].get_bra(result->target);
                    const auto &map = old.maps.at(q), &coefficients = old.endpoint_coefficients[i];
                    auto projected = std::make_shared<GTensor<FL>>(
                        std::vector<MKL_INT>{map->shape[0], coefficients->shape[1]});
                    if (map->shape[0] && map->shape[1] && coefficients->shape[1])
                        GMatrixFunctions<FL>::multiply(map->ref(), 0, coefficients->ref(), 0,
                                                       projected->ref(), FL(1), FL(0));
                    record.endpoint_coefficients.push_back(projected);
                }
                if (record.protected_source && result->state_error_bound(record) > options.protected_loss_tol)
                    throw std::runtime_error("RR protected physical-state error bound exceeds budget");
                result->sources.push_back(std::move(record));
            }
        result->validate();
        return result;
    }

    // Build the fixed prefix directly; no sweep, canonicalization or truncation is allowed here.
    std::shared_ptr<MultiMPS<S, FL>> make_mps(
        const std::shared_ptr<StateInfo<S>> &external_basis,
        const std::vector<FP> &weights, const std::string &tag) const {
        validate();
        if (!external_basis || external_basis->n <= 0 || tag.empty())
            throw std::invalid_argument("RR MPS requires an external basis and tag");
        int ivac = external_basis->find_state(vacuum);
        if (ivac < 0 || external_basis->n_states[ivac] != 1)
            throw std::invalid_argument("RR external vacuum must have dimension one");
        std::vector<const RRSourceRecord<S, FL> *> roots;
        for (const auto &source : sources)
            if (source.protected_source) roots.push_back(&source);
        if (roots.empty() || roots.size() != weights.size())
            throw std::invalid_argument("RR weights must match protected reference roots");
        FP weight_sum = 0;
        for (FP weight : weights) {
            if (!std::isfinite(weight) || weight <= 0)
                throw std::invalid_argument("RR root weights must be finite and positive");
            weight_sum += weight;
        }
        if (std::abs(weight_sum - FP(1)) > FP(1E-12))
            throw std::invalid_argument("RR root weights must sum to one");
        for (const auto *root : roots)
            for (size_t i = 0; i < root->endpoint_quanta.size(); ++i)
                if (-root->endpoint_quanta[i].get_ket() != vacuum ||
                    root->endpoint_coefficients[i]->shape[1] != 1)
                    throw std::invalid_argument("RR reference must have external vacuum only");
        const int center = static_cast<int>(tensors.size()), nsites = center + 1;
        std::vector<std::shared_ptr<StateInfo<S>>> basis;
        for (const auto &site : physical_basis)
            basis.push_back(std::make_shared<StateInfo<S>>(site->deep_copy()));
        basis.push_back(std::make_shared<StateInfo<S>>(external_basis->deep_copy()));
        auto info = std::make_shared<MultiMPSInfo<S>>(nsites, vacuum, std::vector<S>{target}, basis);
        info->target = target;
        info->tag = tag;
        for (int i = 0; i <= nsites; ++i) {
            info->left_dims[i] = std::make_shared<StateInfo<S>>(
                (i <= center ? bond_basis[i] : info->left_dims_fci[i])->deep_copy());
            info->left_dims[i]->collect();
            info->right_dims[i] = std::make_shared<StateInfo<S>>(info->right_dims_fci[i]->deep_copy());
        }
        auto mps = std::make_shared<MultiMPS<S, FL>>(nsites, center, 1, static_cast<int>(roots.size()));
        mps->info = info;
        mps->weights = weights;
        mps->tensors.resize(nsites);
        mps->canonical_form = std::string(center, 'L') + "T";
        for (int i = 0; i < center; ++i)
            mps->tensors[i] = UnfusedMPS<S, FL>::backward_left_fused(i, info, tensors[i], false);
        auto endpoint_info = std::make_shared<SparseMatrixInfo<S>>(
            std::make_shared<VectorAllocator<uint32_t>>());
        endpoint_info->initialize(*info->left_dims[center], *basis.back(), target, false, true);
        for (const auto *root : roots) {
            auto group = std::make_shared<SparseMatrixGroup<S, FL>>(
                std::make_shared<VectorAllocator<FP>>());
            group->allocate({endpoint_info});
            auto endpoint = (*group)[0];
            for (size_t i = 0; i < root->endpoint_quanta.size(); ++i) {
                const S q = root->endpoint_quanta[i].get_bra(target);
                const int block = endpoint_info->find_state(root->endpoint_quanta[i]);
                if (block < 0)
                    throw std::invalid_argument("RR reference sector absent from endpoint");
                const auto &map = root->maps.at(q);
                const auto &coefficients = root->endpoint_coefficients[i];
                GMatrixFunctions<FL>::multiply(map->ref(), 0, coefficients->ref(), 0,
                                               (*endpoint)[block], FL(1), FL(0));
            }
            mps->wfns.push_back(group);
        }
        for (size_t i = 0; i < roots.size(); ++i)
            for (size_t j = 0; j <= i; ++j) {
                FL overlap = 0;
                for (size_t k = 0; k < mps->wfns[i]->total_memory; ++k)
                    overlap += xconj<FL>(mps->wfns[j]->data[k]) * mps->wfns[i]->data[k];
                if (std::abs(overlap - FL(i == j)) > FP(1E-10))
                    throw std::runtime_error("RR protected roots are not orthonormal after embedding");
            }
        return mps;
    }

    // Filesystem staging and the chemical manifest are managed by the original driver.
    void save_data(std::ostream &stream) const {
        validate();
        using rr_detail::write_value;
        using rr_detail::write_string;
        write_value(stream, uint64_t(0x3350435352523242ULL));
        write_value(stream, uint32_t(0x01020304));
        for (uint32_t size : {uint32_t(sizeof(S)), uint32_t(sizeof(FL)),
                             uint32_t(sizeof(ubond_t)), uint32_t(sizeof(MKL_INT))})
            write_value(stream, size);
        write_string(stream, identity.native_build_id);
        write_string(stream, identity.orbital_basis_id);
        write_string(stream, identity.parent_integral_id);
        write_string(stream, identity.projector_id);
        write_value(stream, int32_t(identity.n_elec));
        write_value(stream, vacuum); write_value(stream, target);
        write_value(stream, uint64_t(tensors.size()));
        for (int orbital : identity.internal_spinor_ids) write_value(stream, int32_t(orbital));
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::ostringstream basis_stream(std::ios::binary | std::ios::out);
            physical_basis[i]->save_data(basis_stream);
            write_string(stream, basis_stream.str());
            for (const auto &sector : tensors[i]->data) {
                write_value(stream, uint64_t(sector.size()));
                for (const auto &block : sector) {
                    write_value(stream, block.first.first); write_value(stream, block.first.second);
                    for (MKL_INT dim : block.second->shape) write_value(stream, uint64_t(dim));
                    stream.write(reinterpret_cast<const char *>(block.second->data->data()),
                                 block.second->data->size() * sizeof(FL));
                    if (!stream) throw std::runtime_error("Cannot write RR tensor");
                }
            }
        }
        std::map<const GTensor<FL> *, uint64_t> matrix_ids;
        auto write_matrix = [&](const std::shared_ptr<GTensor<FL>> &matrix) {
            auto found = matrix_ids.find(matrix.get());
            if (found != matrix_ids.end()) {
                write_value(stream, found->second);
                return;
            }
            uint64_t id = matrix_ids.size();
            matrix_ids[matrix.get()] = id;
            write_value(stream, id);
            for (MKL_INT dim : matrix->shape) write_value(stream, uint64_t(dim));
            stream.write(reinterpret_cast<const char *>(matrix->data->data()), matrix->data->size() * sizeof(FL));
            if (!stream) throw std::runtime_error("Cannot write RR source matrix");
        };
        write_value(stream, uint64_t(sources.size()));
        for (const auto &source : sources) {
            write_string(stream, source.source_id);
            write_value(stream, int32_t(source.root_index));
            write_value(stream, uint8_t(source.protected_source));
            write_string(stream, source.column_basis_id);
            write_value(stream, source.prior_state_error_bound);
            write_value(stream, uint64_t(source.maps.size()));
            for (const auto &entry : source.maps) {
                write_value(stream, entry.first);
                write_matrix(entry.second);
                for (FP loss : source.projection_losses.at(entry.first)) write_value(stream, loss);
            }
            write_value(stream, uint64_t(source.endpoint_quanta.size()));
            for (size_t i = 0; i < source.endpoint_quanta.size(); ++i) {
                write_value(stream, source.endpoint_quanta[i]);
                write_matrix(source.endpoint_coefficients[i]);
            }
            write_value(stream, uint64_t(source.schmidt_singular_values.size()));
            for (const auto &entry : source.schmidt_singular_values) {
                write_value(stream, entry.first);
                write_value(stream, source.extraction_discarded_norms.at(entry.first));
                write_value(stream, uint64_t(entry.second.size()));
                for (FP value : entry.second) write_value(stream, value);
            }
        }
    }

    static std::shared_ptr<RenormalizedResidueSpace> load_data(
        std::istream &stream, const RRSpaceIdentity &expected, uint64_t max_bytes) {
        rr_detail::CheckpointReader reader(stream, max_bytes);
        if (reader.value<uint64_t>() != 0x3350435352523242ULL ||
            reader.value<uint32_t>() != 0x01020304)
            throw std::invalid_argument("Unknown RR checkpoint schema or byte order");
        for (uint32_t size : {uint32_t(sizeof(S)), uint32_t(sizeof(FL)),
                             uint32_t(sizeof(ubond_t)), uint32_t(sizeof(MKL_INT))})
            if (reader.value<uint32_t>() != size)
                throw std::invalid_argument("Incompatible RR checkpoint native ABI");
        RRSpaceIdentity identity;
        identity.native_build_id = reader.string();
        identity.orbital_basis_id = reader.string();
        identity.parent_integral_id = reader.string();
        identity.projector_id = reader.string();
        identity.n_elec = reader.value<int32_t>();
        S vacuum = reader.value<S>(), target = reader.value<S>();
        const uint64_t length = reader.count(sizeof(int32_t));
        for (uint64_t i = 0; i < length; ++i)
            identity.internal_spinor_ids.push_back(reader.value<int32_t>());
        identity.validate(length);
        if (!(identity == expected))
            throw std::invalid_argument("RR checkpoint identity differs from requested calculation");
        std::vector<std::shared_ptr<StateInfo<S>>> basis;
        std::vector<std::shared_ptr<SparseTensor<S, FL>>> prefix;
        for (uint64_t i = 0; i < length; ++i) {
            const std::string bytes = reader.string();
            if (bytes.size() < sizeof(total_bond_t) + sizeof(int))
                throw std::invalid_argument("Truncated RR StateInfo");
            int n;
            std::memcpy(&n, bytes.data() + sizeof(total_bond_t), sizeof(int));
            if (n <= 0 || bytes.size() != sizeof(total_bond_t) + sizeof(int) +
                sizeof(uint32_t) * _SI_MEM_SIZE(size_t(n)))
                throw std::invalid_argument("Invalid RR StateInfo payload size");
            auto physical = std::make_shared<StateInfo<S>>();
            std::istringstream basis_stream(bytes, std::ios::binary | std::ios::in);
            physical->load_data(basis_stream);
            basis.push_back(physical);
            auto tensor = std::make_shared<SparseTensor<S, FL>>();
            tensor->data.resize(n);
            for (int p = 0; p < n; ++p) {
                const uint64_t blocks = reader.count(2 * sizeof(S) + 3 * sizeof(uint64_t));
                for (uint64_t j = 0; j < blocks; ++j) {
                    S left = reader.value<S>(), right = reader.value<S>();
                    std::vector<MKL_INT> shape;
                    uint64_t count = 1;
                    for (int d = 0; d < 3; ++d) {
                        const uint64_t dim = reader.value<uint64_t>();
                        if (dim > uint64_t(std::numeric_limits<MKL_INT>::max()) ||
                            (dim && count > uint64_t(std::numeric_limits<MKL_INT>::max()) / dim))
                            throw std::invalid_argument("RR tensor dimensions overflow native indices");
                        shape.push_back(static_cast<MKL_INT>(dim));
                        count *= dim;
                    }
                    if (count > reader.remaining / sizeof(FL))
                        throw std::invalid_argument("RR tensor exceeds checkpoint payload");
                    auto block = std::make_shared<GTensor<FL>>(shape);
                    if (count) reader.read(block->data->data(), count * sizeof(FL));
                    tensor->data[p].push_back({{left, right}, block});
                }
            }
            prefix.push_back(tensor);
        }
        auto result = std::make_shared<RenormalizedResidueSpace>(prefix, basis, vacuum, target, identity);
        std::vector<std::shared_ptr<GTensor<FL>>> matrix_pool;
        auto read_matrix = [&]() {
            const uint64_t id = reader.value<uint64_t>();
            if (id < matrix_pool.size()) return matrix_pool[id];
            if (id != matrix_pool.size()) throw std::invalid_argument("Invalid RR matrix pool index");
            uint64_t rows = reader.value<uint64_t>(), cols = reader.value<uint64_t>();
            const uint64_t limit = uint64_t(std::numeric_limits<MKL_INT>::max());
            if (rows > limit || cols > limit || (cols && rows > limit / cols) ||
                rows * cols > reader.remaining / sizeof(FL))
                throw std::invalid_argument("Invalid RR source matrix payload size");
            auto matrix = std::make_shared<GTensor<FL>>(
                std::vector<MKL_INT>{static_cast<MKL_INT>(rows), static_cast<MKL_INT>(cols)});
            if (rows * cols) reader.read(matrix->data->data(), rows * cols * sizeof(FL));
            matrix_pool.push_back(matrix);
            return matrix;
        };
        const uint64_t nsources = reader.count(5 * sizeof(uint64_t) + sizeof(int32_t) + sizeof(uint8_t) + sizeof(FP));
        for (uint64_t k = 0; k < nsources; ++k) {
            RRSourceRecord<S, FL> source;
            source.source_id = reader.string();
            source.root_index = reader.value<int32_t>();
            const uint8_t protected_source = reader.value<uint8_t>();
            if (protected_source > 1) throw std::invalid_argument("Invalid RR protection flag");
            source.protected_source = protected_source;
            source.column_basis_id = reader.string();
            source.prior_state_error_bound = reader.value<FP>();
            const uint64_t nmaps = reader.count(sizeof(S) + sizeof(uint64_t));
            for (uint64_t j = 0; j < nmaps; ++j) {
                S q = reader.value<S>();
                if (source.maps.count(q)) throw std::invalid_argument("Duplicate RR source sector");
                source.maps[q] = read_matrix();
                const uint64_t cols = uint64_t(source.maps[q]->shape[1]);
                if (cols > reader.remaining / sizeof(FP))
                    throw std::invalid_argument("Truncated RR loss vector");
                auto &losses = source.projection_losses[q];
                losses.resize(cols);
                if (cols) reader.read(losses.data(), cols * sizeof(FP));
            }
            const uint64_t nblocks = reader.count(sizeof(S) + sizeof(uint64_t));
            for (uint64_t j = 0; j < nblocks; ++j) {
                source.endpoint_quanta.push_back(reader.value<S>());
                source.endpoint_coefficients.push_back(read_matrix());
            }
            const uint64_t nsectors = reader.count(sizeof(S) + sizeof(FP) + sizeof(uint64_t));
            for (uint64_t j = 0; j < nsectors; ++j) {
                S q = reader.value<S>();
                if (source.extraction_discarded_norms.count(q))
                    throw std::invalid_argument("Duplicate RR extraction sector");
                source.extraction_discarded_norms[q] = reader.value<FP>();
                const uint64_t nvalues = reader.count(sizeof(FP));
                auto &values = source.schmidt_singular_values[q];
                values.resize(nvalues);
                if (nvalues) reader.read(values.data(), nvalues * sizeof(FP));
            }
            result->sources.push_back(std::move(source));
        }
        if (reader.remaining) throw std::invalid_argument("Trailing RR checkpoint payload");
        result->validate();
        return result;
    }
};
#ifdef _EXPLICIT_TEMPLATE
extern template struct RenormalizedResidueSpace<SGF, std::complex<double>>;
#endif
} // namespace block2

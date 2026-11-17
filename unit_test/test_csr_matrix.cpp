
#include "block2_core.hpp"
#include <gtest/gtest.h>

using namespace block2;

class TestCSRMatrix : public ::testing::Test {
  protected:
    typedef double FP;
    static const int n_tests = 200;
    size_t isize = 1LL << 24;
    size_t dsize = 1LL << 32;
    double sparsity = 0.5;
    void fill_sparse_double(double *data, size_t n) {
        Random::fill<double>(data, n);
        if (Random::rand_double() > 0.2) {
            for (size_t i = 0; i < n; i++)
                if (Random::rand_double() < sparsity)
                    data[i] = 0;
        }
    }
    void SetUp() override {
        Random::rand_seed(0);
        frame_<FP>() = make_shared<DataFrame<FP>>(isize, dsize, "nodex");
    }
    void TearDown() override {
        frame_<FP>()->activate(0);
        assert(ialloc_()->used == 0 && dalloc_<FP>()->used == 0);
        frame_<FP>() = nullptr;
    }
};

template <typename FL> FL rotation_value(double real, double imag) {
    return FL(real);
}

template <>
complex<double> rotation_value<complex<double>>(double real, double imag) {
    return complex<double>(real, imag);
}

template <typename FL> void check_csr_operator_rotation() {
    typedef SparseMatrix<SZ, FL> Matrix;
    const SZ q(0, 0, 0);
    auto make_info = [&](int m, int n) {
        auto info = make_shared<SparseMatrixInfo<SZ>>();
        info->allocate(1);
        info->delta_quantum = info->quanta[0] = q;
        info->is_wavefunction = info->is_fermion = false;
        info->n_states_bra[0] = m;
        info->n_states_ket[0] = n;
        return info;
    };
    auto make_matrix = [&](const shared_ptr<SparseMatrixInfo<SZ>> &info) {
        auto mat = make_shared<Matrix>(make_shared<VectorAllocator<double>>());
        mat->allocate(info);
        return mat;
    };
    auto cg = make_shared<CG<SZ>>();
    OperatorFunctions<SZ, FL> dense_op(cg);
    CSROperatorFunctions<SZ, FL> csr_op(cg);
    for (bool trans : {false, true})
        for (bool dense_storage : {false, true})
            for (bool factored : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "trans=" << trans
                             << " dense=" << dense_storage
                             << " factored=" << factored);
                auto ai = make_info(5, 4);
                auto bi = make_info(trans ? 3 : 5, trans ? 5 : 3);
                auto ki = make_info(trans ? 2 : 4, trans ? 4 : 2);
                auto ci = make_info(3, 2);
                auto a = make_matrix(ai), bra = make_matrix(bi);
                auto ket = make_matrix(ki), dense = make_matrix(ci);
                auto sparse = make_matrix(ci);
                for (int i = 0; i < 5; i++)
                    for (int j = 0; j < 4; j++)
                        if (dense_storage || i == j)
                            (*a)[0](i, j) = rotation_value<FL>(
                                0.1 + 0.2 * i - 0.07 * j, 0.03 * (i - j));
                for (auto rot : {bra, ket})
                    for (size_t i = 0; i < rot->total_memory; i++)
                        rot->data[i] = rotation_value<FL>(
                            sin(double(i + 1)), cos(double(i + 2)));
                for (size_t i = 0; i < dense->total_memory; i++)
                    dense->data[i] = sparse->data[i] =
                        rotation_value<FL>(0.01 * i, -0.02 * i);
                auto csr = make_shared<CSRSparseMatrix<SZ, FL>>();
                csr->from_dense(a);
                EXPECT_EQ((*csr)[0].nnz == (*csr)[0].size(), dense_storage);
                FL scale = rotation_value<FL>(0.6, -0.4);
                if (factored) {
                    a->factor = csr->factor = rotation_value<FL>(0.8, -0.1);
                    bra->factor = rotation_value<FL>(0.7, 0.2);
                    ket->factor = rotation_value<FL>(0.3, -0.8);
                }
                dense_op.tensor_rotate(a, dense, bra, ket, trans, scale);
                csr_op.tensor_rotate(csr, sparse, bra, ket, trans, scale);
                FL prefactor = scale * a->factor * xconj<FL>(bra->factor) * ket->factor;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 2; j++) {
                        FL expected = rotation_value<FL>(0.01 * (i * 2 + j),
                                                         -0.02 * (i * 2 + j));
                        for (int p = 0; p < 5; p++)
                            for (int r = 0; r < 4; r++)
                                expected += prefactor * xconj<FL>(trans
                                    ? (*bra)[0](i, p) : (*bra)[0](p, i)) *
                                    (*a)[0](p, r) * (trans
                                    ? (*ket)[0](j, r) : (*ket)[0](r, j));
                        EXPECT_LE(abs((*dense)[0](i, j) - expected), 1e-12);
                        EXPECT_LE(abs((*sparse)[0](i, j) - expected), 1e-12);
                    }
                csr->deallocate();
                for (auto mat : {a, bra, ket, dense, sparse}) mat->deallocate();
                for (auto info : {ci, ki, bi, ai}) info->deallocate();
            }
}

TEST_F(TestCSRMatrix, RealOperatorRotationAbs1eMinus12) {
    check_csr_operator_rotation<double>();
}

#ifdef _USE_COMPLEX
TEST_F(TestCSRMatrix, ComplexOperatorRotationAbs1eMinus12) {
    check_csr_operator_rotation<complex<double>>();
}
#endif

TEST_F(TestCSRMatrix, TestIadd) {
    Timer t;
    double dst = 0.0, spt = 0.0;
    for (int i = 0; i < n_tests * 10; i++) {
        int ma = Random::rand_int(0, 2) ? Random::rand_int(1, 7)
                                        : Random::rand_int(1, 200),
            na = Random::rand_int(0, 2) ? Random::rand_int(1, 7)
                                        : Random::rand_int(1, 200);
        MatrixRef a(dalloc_<FP>()->allocate(ma * na), ma, na);
        MatrixRef b(dalloc_<FP>()->allocate(ma * na), ma, na);
        MatrixRef stda(dalloc_<FP>()->allocate(ma * na), ma, na);
        fill_sparse_double(a.data, a.size());
        fill_sparse_double(b.data, b.size());
        fill_sparse_double(stda.data, stda.size());
        bool conj = Random::rand_int(0, 2);
        MatrixRef tb = b;
        if (conj) {
            tb = MatrixRef(dalloc_<FP>()->allocate(ma * na), na, ma);
            for (int ib = 0; ib < ma; ib++)
                for (int jb = 0; jb < na; jb++)
                    tb(jb, ib) = b(ib, jb);
        }
        double alpha = Random::rand_double();
        MatrixFunctions::copy(a, stda);
        t.get_time();
        MatrixFunctions::iadd(a, tb, alpha, conj);
        dst += t.get_time();
        GCSRMatrix<double> ca, cb;
        ca.from_dense(stda);
        cb.from_dense(tb);
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0, a.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::iadd(ca, cb, alpha, conj);
        spt += t.get_time();
        ca.to_dense(stda);
        ASSERT_TRUE(MatrixFunctions::all_close(stda, a, 1E-10, 0.0));
        if (conj)
            tb.deallocate();
        stda.deallocate();
        b.deallocate();
        a.deallocate();
    }
    cout << "IADD dense T = " << dst << " csr T = " << spt << endl;
}

TEST_F(TestCSRMatrix, TestMultiply) {
    Timer t;
    double dst = 0.0, spt = 0.0;
    for (int i = 0; i < n_tests; i++) {
        int ma = Random::rand_int(1, 200), na = Random::rand_int(1, 200);
        int mb = na, nb = Random::rand_int(1, 200);
        MatrixRef a(dalloc_<FP>()->allocate(ma * na), ma, na);
        MatrixRef b(dalloc_<FP>()->allocate(mb * nb), mb, nb);
        MatrixRef c(dalloc_<FP>()->allocate(ma * nb), ma, nb);
        MatrixRef stdc(dalloc_<FP>()->allocate(ma * nb), ma, nb);
        fill_sparse_double(a.data, a.size());
        fill_sparse_double(b.data, b.size());
        fill_sparse_double(stdc.data, stdc.size());
        bool conja = Random::rand_int(0, 2);
        bool conjb = Random::rand_int(0, 2);
        MatrixRef ta = a, tb = b;
        if (conja) {
            ta = MatrixRef(dalloc_<FP>()->allocate(ma * na), na, ma);
            for (int ia = 0; ia < ma; ia++)
                for (int ja = 0; ja < na; ja++)
                    ta(ja, ia) = a(ia, ja);
        }
        if (conjb) {
            tb = MatrixRef(dalloc_<FP>()->allocate(mb * nb), nb, mb);
            for (int ib = 0; ib < mb; ib++)
                for (int jb = 0; jb < nb; jb++)
                    tb(jb, ib) = b(ib, jb);
        }
        double alpha = Random::rand_double();
        double cfactor = Random::rand_double();
        MatrixFunctions::copy(c, stdc);
        t.get_time();
        MatrixFunctions::multiply(ta, conja, tb, conjb, c, alpha, cfactor);
        dst += t.get_time();
        GCSRMatrix<double> ca, cb, cc;
        ca.from_dense(ta);
        cb.from_dense(tb);
        cc.from_dense(stdc);
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0, c.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::multiply(ca, conja, cb, conjb, cc, alpha,
                                              cfactor);
        spt += t.get_time();
        cc.to_dense(stdc);
        ASSERT_TRUE(MatrixFunctions::all_close(stdc, c, 1E-10, 0.0));
        if (conjb)
            tb.deallocate();
        if (conja)
            ta.deallocate();
        stdc.deallocate();
        c.deallocate();
        b.deallocate();
        a.deallocate();
    }
    cout << "MULTI dense T = " << dst << " csr T = " << spt << endl;
}

TEST_F(TestCSRMatrix, TestRotate) {
    Timer t;
    double dst = 0.0, spt = 0.0;
    for (int i = 0; i < n_tests; i++) {
        int mk = Random::rand_int(1, 300), nk = Random::rand_int(1, 300);
        int mb = Random::rand_int(1, 300), nb = Random::rand_int(1, 300);
        MatrixRef k(dalloc_<FP>()->allocate(mk * nk), mk, nk);
        MatrixRef b(dalloc_<FP>()->allocate(mb * nb), mb, nb);
        MatrixRef a(dalloc_<FP>()->allocate(nb * mk), nb, mk);
        MatrixRef c(dalloc_<FP>()->allocate(mb * nk), mb, nk);
        MatrixRef cc(dalloc_<FP>()->allocate(mb * nk), mb, nk);
        fill_sparse_double(k.data, k.size());
        fill_sparse_double(b.data, b.size());
        fill_sparse_double(a.data, a.size());
        bool conjk = Random::rand_int(0, 2);
        bool conjb = Random::rand_int(0, 2);
        MatrixRef tk = k, tb = b;
        if (conjk) {
            tk = MatrixRef(dalloc_<FP>()->allocate(mk * nk), nk, mk);
            for (int ik = 0; ik < mk; ik++)
                for (int jk = 0; jk < nk; jk++)
                    tk(jk, ik) = k(ik, jk);
        }
        if (conjb) {
            tb = MatrixRef(dalloc_<FP>()->allocate(mb * nb), nb, mb);
            for (int ib = 0; ib < mb; ib++)
                for (int jb = 0; jb < nb; jb++)
                    tb(jb, ib) = b(ib, jb);
        }
        double alpha = Random::rand_double();
        c.clear();
        t.get_time();
        MatrixFunctions::rotate(a, c, tb, conjb, tk, conjk, alpha);
        dst += t.get_time();
        GCSRMatrix<double> ca, cb, ck;
        ca.from_dense(a);
        cb.from_dense(tb);
        ck.from_dense(tk);
        // spket * a * spbra
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::rotate(a, cc, cb, conjb, ck, conjk, alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-10, 0.0));
        // spket * a * bra
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::rotate(a, cc, tb, conjb, ck, conjk, alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-10, 0.0));
        // ket * a * spbra
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::rotate(a, cc, cb, conjb, tk, conjk, alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-10, 0.0));
        // ket * spa * bra
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::rotate(ca, cc, tb, conjb, tk, conjk,
                                            alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-10, 0.0));
        if (conjb)
            tb.deallocate();
        if (conjk)
            tk.deallocate();
        cc.deallocate();
        c.deallocate();
        a.deallocate();
        b.deallocate();
        k.deallocate();
    }
    cout << "ROTATE dense T = " << dst << " csr T = " << spt / 4 << endl;
}

TEST_F(TestCSRMatrix, TestTensorProductDiagonal) {
    Timer t;
    double dst = 0.0, spt = 0.0;
    for (int i = 0; i < n_tests; i++) {
        int ma = Random::rand_int(1, 200), na = ma;
        int mb = Random::rand_int(1, 200), nb = mb;
        MatrixRef a(dalloc_<FP>()->allocate(ma * na), ma, na);
        MatrixRef b(dalloc_<FP>()->allocate(mb * nb), mb, nb);
        MatrixRef c(dalloc_<FP>()->allocate(ma * nb), ma, nb);
        MatrixRef cc(dalloc_<FP>()->allocate(ma * nb), ma, nb);
        fill_sparse_double(a.data, a.size());
        fill_sparse_double(b.data, b.size());
        c.clear();
        double alpha = Random::rand_double();
        t.get_time();
        MatrixFunctions::tensor_product_diagonal(0, a, b, c, alpha);
        dst += t.get_time();
        GCSRMatrix<double> ca, cb;
        ca.from_dense(a);
        cb.from_dense(b);
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product_diagonal(0, ca, b, cc,
                                                             alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-15, 0.0));
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product_diagonal(0, a, cb, cc,
                                                             alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-15, 0.0));
        cc.clear();
        memset(dalloc_<FP>()->data + dalloc_<FP>()->used, 0,
               cc.size() * sizeof(double));
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product_diagonal(0, ca, cb, cc,
                                                             alpha);
        spt += t.get_time();
        ASSERT_TRUE(MatrixFunctions::all_close(cc, c, 1E-15, 0.0));
        cc.deallocate();
        c.deallocate();
        b.deallocate();
        a.deallocate();
    }
    cout << "TP-DIAG dense T = " << dst << " csr T = " << spt / 3 << endl;
}

TEST_F(TestCSRMatrix, TestTensorProduct) {
    Timer t;
    double dst = 0.0, spt = 0.0;
    for (int i = 0; i < n_tests; i++) {
        int ii = Random::rand_int(0, 3), jj = Random::rand_int(0, 2);
        int ma = Random::rand_int(1, 700), na = Random::rand_int(1, 700);
        int mb = Random::rand_int(1, 700), nb = Random::rand_int(1, 700);
        if (ii == 0)
            ma = na = 1;
        else if (ii == 1)
            mb = nb = 1;
        else {
            ma = Random::rand_int(1, 50), na = Random::rand_int(1, 50);
            mb = Random::rand_int(1, 50), nb = Random::rand_int(1, 50);
        }
        int mc = ma * mb * (jj + 1), nc = na * nb * (jj + 1);
        MatrixRef a(dalloc_<FP>()->allocate(ma * na), ma, na);
        MatrixRef b(dalloc_<FP>()->allocate(mb * nb), mb, nb);
        MatrixRef c(dalloc_<FP>()->allocate(mc * nc), mc, nc);
        MatrixRef xc(dalloc_<FP>()->allocate(mc * nc), mc, nc);
        fill_sparse_double(a.data, a.size());
        fill_sparse_double(b.data, b.size());
        c.clear();
        bool conja = Random::rand_int(0, 2);
        bool conjb = Random::rand_int(0, 2);
        MatrixRef ta = a, tb = b;
        if (conja) {
            ta = MatrixRef(dalloc_<FP>()->allocate(ma * na), na, ma);
            for (int ia = 0; ia < ma; ia++)
                for (int ja = 0; ja < na; ja++)
                    ta(ja, ia) = a(ia, ja);
        }
        if (conjb) {
            tb = MatrixRef(dalloc_<FP>()->allocate(mb * nb), nb, mb);
            for (int ib = 0; ib < mb; ib++)
                for (int jb = 0; jb < nb; jb++)
                    tb(jb, ib) = b(ib, jb);
        }
        int cm_stride = Random::rand_int(0, mc - ma * mb + 1);
        int cn_stride = Random::rand_int(0, nc - na * nb + 1);
        int c_stride = cm_stride * c.n + cn_stride;
        double alpha = Random::rand_double() * 0 + 1;
        t.get_time();
        MatrixFunctions::tensor_product(ta, conja, tb, conjb, c, alpha,
                                        c_stride);
        dst += t.get_time();
        GCSRMatrix<double> ca, cb, cc(c.m, c.n);
        ca.from_dense(ta);
        cb.from_dense(tb);
        // sp x sp
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product(ca, conja, cb, conjb, cc,
                                                    alpha, c_stride);
        spt += t.get_time();
        cc.to_dense(xc);
        cc.deallocate();
        ASSERT_TRUE(MatrixFunctions::all_close(xc, c, 1E-15, 0.0));
        // sp x ds
        cc = GCSRMatrix<double>(c.m, c.n);
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product(ca, conja, tb, conjb, cc,
                                                    alpha, c_stride);
        spt += t.get_time();
        cc.to_dense(xc);
        cc.deallocate();
        ASSERT_TRUE(MatrixFunctions::all_close(xc, c, 1E-15, 0.0));
        // ds x sp
        cc = GCSRMatrix<double>(c.m, c.n);
        t.get_time();
        GCSRMatrixFunctions<double>::tensor_product(ta, conja, cb, conjb, cc,
                                                    alpha, c_stride);
        spt += t.get_time();
        cc.to_dense(xc);
        cc.deallocate();
        ASSERT_TRUE(MatrixFunctions::all_close(xc, c, 1E-15, 0.0));
        if (conjb)
            tb.deallocate();
        if (conja)
            ta.deallocate();
        xc.deallocate();
        c.deallocate();
        b.deallocate();
        a.deallocate();
    }
    cout << "TP dense T = " << dst << " csr T = " << spt / 3 << endl;
}

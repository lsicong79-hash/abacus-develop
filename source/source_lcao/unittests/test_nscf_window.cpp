#include "source_lcao/nscf_window.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <vector>

namespace
{
template <class T>
T value(int k, std::size_t i)
{
    return T(100 * k + static_cast<int>(i) + 1);
}

template <>
std::complex<double> value(int k, std::size_t i)
{
    return {100.0 * k + i + 1.0, -20.0 * k - i};
}

// Real Psi storage, production anonymous scratch, exact round-trip values.
template <class T>
void check_slots(int total, int slots)
{
    const int bands = 3;
    const int basis = 5;
    const std::size_t block = ModuleBase::matrix_size(bands, basis);
    psi::Psi<T> psi(slots, bands, basis, basis, true);
    nscf_window::State<T> window(&psi, total, testing::TempDir(), true);
    for (int k = 0; k < total; ++k)
    {
        window.begin(k);
        for (std::size_t i = 0; i < block; ++i)
            psi.get_pointer()[i] = value<T>(k, i);

        window.save(k);
        std::vector<T> dm(block);
        for (std::size_t i = 0; i < block; ++i)
            dm[i] = value<T>(k, i);
        window.save_dm(k, dm);
    }
    EXPECT_EQ(window.wave_written, (total - slots + 1) * block * sizeof(T));
    EXPECT_EQ(window.actual_bytes(window.waves), window.wave_written);
    EXPECT_EQ(window.actual_bytes(window.matrices), total * block * sizeof(T));

    // Interleave earlier/later points; the resident tail may never be overwritten.
    std::vector<int> indices;
    for (int k = 0; k < total; ++k)
    {
        indices.push_back(k);
        indices.push_back(total - 1 - k);
    }
    std::vector<T> staged;
    const std::vector<T> empty;
    for (int k : indices)
    {
        window.select(k);
        const std::vector<T>& dm = nscf_window::read_dmk(empty, &window, k, staged, block);
        for (std::size_t i = 0; i < block; ++i)
        {
            EXPECT_EQ(psi.get_pointer()[i], value<T>(k, i));
            EXPECT_EQ(dm[i], value<T>(k, i));
        }
    }
    EXPECT_EQ(window.total, total);
    EXPECT_EQ(psi.get_nk(), slots);
}

TEST(NscfWindow, ScalarAndSpinorTailRoundTrip)
{
    for (int slots = 1; slots <= 3; ++slots)
    {
        check_slots<double>(5, slots);
        check_slots<std::complex<double>>(5, slots);
    }
}

TEST(NscfWindow, WideLogicalIndex)
{
    const std::size_t per_k = ModuleBase::matrix_size(40000, 20000);
    EXPECT_EQ(per_k * 32, 25600000000ULL);
    EXPECT_EQ(ModuleBase::matrix_index(39999, 19999, 20000), per_k - 1);
}
} // namespace

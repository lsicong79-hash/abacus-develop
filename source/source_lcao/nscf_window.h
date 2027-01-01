#ifndef ABACUS_NSCF_WINDOW_H
#define ABACUS_NSCF_WINDOW_H
// CPU-LCAO fixed-density NSCF k-window. The energy solver owns this state.
#include "source_psi/psi.h"
#include "source_base/matrix.h"
#include "source_base/parallel_reduce.h"
#include "source_estate/module_dm/density_matrix.h"
#include "source_estate/module_dm/dm_from_psi.h"
#include <cstdio>
#include <ostream>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include <type_traits>
#include <string>
#include <cstdlib>
#include <unistd.h>
#include <sys/stat.h>


namespace nscf_window
{
template <class T>
struct State
{
    psi::Psi<T>* psi;
    int total;
    int slots;
    std::size_t block;
    std::string directory;
    std::FILE* waves = nullptr;
    std::FILE* matrices = nullptr;
    std::vector<int> tags;
    const bool output_dmk;
    int peak_dmk_slots = 0;
    unsigned long long dmr_accumulator_bytes = 0;
    unsigned long long wave_read = 0;
    unsigned long long wave_written = 0;
    unsigned long long dm_read = 0;
    unsigned long long dm_written = 0;

    State(psi::Psi<T>* p, int n, const std::string& dir, bool output_dmk_in)
        : psi(p), total(n), directory(dir), output_dmk(output_dmk_in)
    {
        slots = p->get_nk();
        block = ModuleBase::matrix_size(p->get_nbands(), p->get_nbasis());
        tags.assign(slots, -1);
        waves = open_scratch();
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    ~State()
    {
        if (waves) std::fclose(waves);
        if (matrices) std::fclose(matrices);
    }

    std::FILE* open_scratch()
    {
        std::string name = directory + "/.nscf-window-XXXXXX";
        std::vector<char> path(name.begin(), name.end());
        path.push_back('\0');
        const int fd = ::mkstemp(path.data());
        if (fd < 0)
            throw std::runtime_error("Cannot create NSCF scratch in the output directory");
        if (::unlink(path.data()) != 0)
        {
            ::close(fd);
            throw std::runtime_error("Cannot unlink NSCF scratch");
        }
        std::FILE* stream = ::fdopen(fd, "w+b");
        if (!stream)
        {
            ::close(fd);
            throw std::runtime_error("Cannot open NSCF scratch stream");
        }
        return stream;
    }

    unsigned long long actual_bytes(std::FILE* stream)
    {
        if (!stream) return 0;
        struct stat info;
        if (std::fflush(stream) != 0 || ::fstat(::fileno(stream), &info) != 0)
            throw std::runtime_error("Cannot inspect NSCF scratch");
        return static_cast<unsigned long long>(info.st_size);
    }

    void seek(std::FILE* stream, std::size_t elements)
    {
        if (::fseeko(stream, static_cast<off_t>(elements * sizeof(T)), SEEK_SET) != 0)
            throw std::runtime_error("NSCF scratch seek failed");
    }

    // The final slots-1 k points have distinct resident slots after the solve.
    // Retain them for all consumers; use the one other slot for earlier k points.
    int streamed_k_count() const { return total - slots + 1; }

    void begin(int k)
    {
        psi->fix_k(k % slots);
    }

    void save(int k)
    {
        if (k < streamed_k_count())
        {
            const std::size_t offset = static_cast<std::size_t>(k) * block;
            seek(waves, offset);
            if (std::fwrite(psi->get_pointer(), sizeof(T), block, waves) != block)
                throw std::runtime_error("NSCF wavefunction scratch write failed");
            wave_written += block * sizeof(T);
        }
        tags[k % slots] = k;
    }

    void select(int k)
    {
        const int streamed = streamed_k_count();
        const int slot = k < streamed ? (streamed - 1) % slots : k % slots;
        psi->fix_k(slot);
        if (tags[slot] != k)
        {
            const std::size_t offset = static_cast<std::size_t>(k) * block;
            seek(waves, offset);
            if (std::fread(psi->get_pointer(), sizeof(T), block, waves) != block)
                throw std::runtime_error("NSCF wavefunction scratch read failed");
            wave_read += block * sizeof(T);
            tags[slot] = k;
        }
    }

    void save_dm(int k, const std::vector<T>& values)
    {
        if (!matrices) matrices = open_scratch();
        const std::size_t offset = static_cast<std::size_t>(k) * values.size();
        seek(matrices, offset);
        if (std::fwrite(values.data(), sizeof(T), values.size(), matrices) != values.size())
            throw std::runtime_error("NSCF DMK scratch write failed");
        dm_written += values.size() * sizeof(T);
    }

    void read_dm(int k, std::vector<T>& values, std::size_t n)
    {
        values.resize(n);
        const std::size_t offset = static_cast<std::size_t>(k) * n;
        seek(matrices, offset);
        if (std::fread(values.data(), sizeof(T), n, matrices) != n)
            throw std::runtime_error("NSCF DMK scratch read failed");
        dm_read += n * sizeof(T);
    }
};

template <class T>
void select(const psi::Psi<T>* psi, State<T>* window, int k)
{
    if (window) window->select(k);
    else psi->fix_k(k);
}

// Emit true scratch traffic after all output consumers complete.
template <class T>
void report_io(const State<T>* window, const int rank, std::ostream& out)
{
    if (!window) return;
    unsigned long long totals[4] = {window->wave_written, window->wave_read, window->dm_written, window->dm_read};
    Parallel_Reduce::reduce_all(totals, 4);
    if (rank == 0)
        out << "NSCF k window: scratch bytes actually written/read, wavefunction "
            << totals[0] << "/" << totals[1] << ", DMK " << totals[2] << "/" << totals[3] << std::endl;
}

template <class T>
const std::vector<T>& read_dmk(const std::vector<T>& resident, State<T>* window, const int k,
                               std::vector<T>& staged, const std::size_t size)
{
    if (window && window->matrices && resident.empty())
    {
        window->read_dm(k, staged, size);
        return staged;
    }
    return resident;
}

template <class T>
int total(const psi::Psi<T>* psi, const State<T>* window)
{
    return window ? window->total : psi->get_nk();
}
// Construct one actual DMK at a time using the original native kernel, and
// accumulate the original pauli/phase transformed DMR before any writer cutoff.
template <class T>
void fold(const Parallel_Orbitals* pv, const ModuleBase::matrix& weights, const psi::Psi<T>& p,
          module_dm::DensityMatrix<T, double>& dm, int nspin, bool save_dmk, State<T>& s)
{
    std::vector<std::vector<T>>& dmk=dm.get_dmk_vec();
    std::vector<hamilt::HContainer<double>*>& dmr=dm.get_dmr_vec();
    const int spin_mult = nspin == 2 ? 2 : 1;
    if (dmr.size() != static_cast<std::size_t>(spin_mult))
    {
        // Preserve the original density-matrix initialization diagnostic.
        dm.cal_dmr(0);
        return;
    }
    const std::size_t nk_local_matrix = pv->para_2d().size();
    std::vector<std::vector<double>> accumulated;
    std::unique_ptr<hamilt::HContainer<std::complex<double>>> spinor;
    unsigned long long accumulator_bytes = 0;
    if (nspin == 4)
    {
        spinor.reset(new hamilt::HContainer<std::complex<double>>(dmr[0]->get_paraV()));
        std::vector<int> ijrs = dmr[0]->get_ijr_info();
        spinor->insert_ijrs(&ijrs);
        spinor->allocate();
        spinor->set_zero();
        accumulator_bytes = spinor->get_nnr() * sizeof(std::complex<double>);
    }
    else
    {
        accumulated.reserve(dmr.size());
        for (hamilt::HContainer<double>* r : dmr)
        {
            accumulated.emplace_back(r->get_nnr(), 0.0);
            accumulator_bytes += r->get_nnr() * sizeof(double);
        }
    }
    s.dmr_accumulator_bytes = std::max(s.dmr_accumulator_bytes, accumulator_bytes);
    ModuleBase::matrix one(1, weights.nc);
    const int per_spin = s.total / spin_mult;
    for (int k = 0; k < per_spin; ++k)
    {
        for (int is = 0; is < spin_mult; ++is)
        {
            const int ik = k + is * per_spin;
            s.select(ik);
            for (int b = 0; b < weights.nc; ++b)
                one(0, b) = weights(ik, b);
            psi::Psi<T> view(p.get_pointer(), 1, p.get_nbands(), p.get_nbasis(), p.get_nbasis(), true);
            dmk[ik].resize(nk_local_matrix);
            module_dm::dmk_from_psi(pv, one, 0, view, dmk[ik].data());
            if (save_dmk) s.save_dm(ik, dmk[ik]);
        }
        s.peak_dmk_slots = std::max(s.peak_dmk_slots, spin_mult);
        if (spinor)
        {
            dm.accumulate_dmr_full(spinor.get(), k);
        }
        else
        {
            dm.cal_dmr(k);
            for (std::size_t is = 0; is < dmr.size(); ++is)
            {
                const double* raw = dmr[is]->get_wrapper();
                for (std::size_t i = 0; i < accumulated[is].size(); ++i)
                    accumulated[is][i] += raw[i];
            }
        }
        for (int is = 0; is < spin_mult; ++is)
        {
            const int ik = k + is * per_spin;
            std::vector<T>().swap(dmk[ik]);
        }
    }
    if (spinor)
        dm.finish_soc_dmr(*spinor);
    else
        for (std::size_t is = 0; is < dmr.size(); ++is)
            std::copy(accumulated[is].begin(), accumulated[is].end(), dmr[is]->get_wrapper());
}

template <class T>
void fold_ldos(const Parallel_Orbitals* pv, const ModuleBase::matrix& weights, const psi::Psi<T>& psi,
               module_dm::DensityMatrix<T, double>& dm, const int nspin, const Grid_Driver* gd,
               const UnitCell* ucell, State<T>* window)
{
    if (window)
    {
        dm.init_dmr(gd, ucell);
        fold(pv, weights, psi, dm, nspin, false, *window);
    }
    else
    {
        module_dm::dm_from_psi(pv, weights, psi, dm);
        dm.init_dmr(gd, ucell);
        dm.cal_dmr(-1);
    }
}
}

#endif

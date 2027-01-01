#include "source_lcao/nscf_window.h"
#include "write_proj_band_lcao.h"

#include "source_base/global_function.h"
#include "source_base/global_variable.h"
#include "source_base/matrix.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/parallel_device.h"
#include "source_base/timer.h"
#include "source_io/module_output/write_notice.h"
#include "source_io/module_parameter/parameter.h"
#include "source_lcao/hamilt_lcao.h"

#include <algorithm>
#include <complex>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <vector>

namespace
{

const double* overlap(hamilt::Hamilt<double>* hamilt, const int /*ik*/, const int /*nspin*/)
{
    const hamilt::HamiltLCAO<double, double>* lcao =
        dynamic_cast<const hamilt::HamiltLCAO<double, double>*>(hamilt);
    return lcao->getSk();
}

const std::complex<double>* overlap(hamilt::Hamilt<std::complex<double>>* hamilt, const int ik, const int nspin)
{
    if (nspin == 4)
    {
        hamilt::HamiltLCAO<std::complex<double>, std::complex<double>>* lcao =
            dynamic_cast<hamilt::HamiltLCAO<std::complex<double>, std::complex<double>>*>(hamilt);
        lcao->updateSk(ik, 1);
        return lcao->getSk();
    }
    hamilt::HamiltLCAO<std::complex<double>, double>* lcao =
        dynamic_cast<hamilt::HamiltLCAO<std::complex<double>, double>*>(hamilt);
    lcao->updateSk(ik, 1);
    return lcao->getSk();
}

double orbital_weight(const double sc, const double c)
{
    return sc * c;
}

double orbital_weight(const std::complex<double> sc, const std::complex<double> c)
{
    return std::real(sc * std::conj(c));
}

#ifdef __MPI
void overlap_gemv(const double* sk, const double* c, double* sc,
                  const int nlocal, const int band, const int* desc, const int* desc_sc)
{
    const char trans = 'T';
    const int one = 1;
    const double alpha = 1.0;
    const double beta = 0.0;
    pdgemv_(&trans, &nlocal, &nlocal, &alpha, sk, &one, &one, desc, c, &one, &band, desc,
            &one, &beta, sc, &one, &one, desc_sc, &one);
}

void overlap_gemv(const std::complex<double>* sk, const std::complex<double>* c, std::complex<double>* sc,
                  const int nlocal, const int band, const int* desc, const int* desc_sc)
{
    const char trans = 'C';
    const int one = 1;
    const double alpha[2] = {1.0, 0.0};
    const double beta[2] = {0.0, 0.0};
    pzgemv_(&trans, &nlocal, &nlocal, alpha, sk, &one, &one, desc, c, &one, &band, desc,
            &one, beta, sc, &one, &one, desc_sc, &one);
}
#endif

template <typename TK>
void project_band(const TK* sk, const TK* c, TK* sc, const int nlocal, const int ib,
                  const Parallel_Blkcyclic& grid)
{
#ifdef __MPI
    const int* desc = grid.desc();
    const int one = 1;
    const int band = ib + 1;
    // A single result column, on the process column owning this band.
    const int owner = (desc[7] + ib / desc[5]) % grid.ncproc();
    int desc_sc[9];
    int info = 0;
    descinit_(desc_sc, &nlocal, &one, &desc[4], &desc[5], &desc[6], &owner,
              &desc[1], &desc[8], &info);
    overlap_gemv(sk, c, sc, nlocal, band, desc, desc_sc);
#else
    const char trans = std::is_same<TK, double>::value ? 'T' : 'C';
    const TK* band = c + static_cast<std::size_t>(ib) * nlocal;
    const TK alpha = TK(1);
    const TK beta = TK(0);
    BlasConnector::gemv(trans, nlocal, nlocal, alpha, sk, nlocal, band, 1, beta, sc, 1);
#endif
}

void write_orbital_header(std::ostream& out, const UnitCell& ucell, const int orbital, const int npol)
{
    const int iw = orbital * npol;
    const int iat = ucell.iwt2iat[iw];
    const int j = ucell.iwt2iw[iw] / npol;
    const int index = ucell.get_iat2iwt()[iat] + j;
    const Atom& atom = ucell.atoms[ucell.iat2it[iat]];
    out << "<orbital\n";
    out << std::setw(6) << "index=\"" << std::setw(40) << index + 1 << "\"\n";
    out << std::setw(5) << "atom_index=\"" << std::setw(40) << iat + 1 << "\"\n";
    out << std::setw(8) << "species=\"" << atom.label << "\"\n";
    out << std::setw(2) << "l=\"" << std::setw(40) << atom.iw2l[j] << "\"\n";
    out << std::setw(2) << "m=\"" << std::setw(40) << atom.iw2m[j] << "\"\n";
    out << std::setw(2) << "z=\"" << std::setw(40) << atom.iw2n[j] + 1 << "\"\n>\n<data>\n";
}

// Gather bounded, contiguous spans of the orbital-major XML stream. No rank
// holds a second full projection table, including the writing rank.
void write_weights(std::ostream& out, const bool root, const UnitCell& ucell,
                   const int npol, const int norbitals, const int nks, const int nbands,
                   const std::vector<int>& local_orbital, const int norbitals_local,
                   const std::vector<int>& local_bands, const std::vector<double>& weights)
{
    const std::size_t total = ModuleBase::matrix_size(norbitals, nbands) * nks;
    const std::size_t span_size = 1024 * 1024;
    const std::size_t buffer_size = std::min(total, span_size);
    std::vector<double> span(buffer_size);
    const int nbands_local = static_cast<int>(local_bands.size());
    for (std::size_t begin = 0; begin < total;)
    {
        const int count = static_cast<int>(std::min(buffer_size, total - begin));
        std::fill_n(span.data(), count, 0.0);
        for (int offset = 0; offset < count;)
        {
            const std::size_t pos = begin + offset;
            const int ib = pos % nbands;
            const std::size_t row = pos / nbands;
            const int orbital = row / nks;
            const int ik = row % nks;
            const int length = std::min(nbands - ib, count - offset);
            const int ip = local_orbital[orbital];
            if (ip >= 0)
            {
                std::vector<int>::const_iterator band =
                    std::lower_bound(local_bands.begin(), local_bands.end(), ib);
                for (; band != local_bands.end() && *band < ib + length; ++band)
                {
                    const int ic = static_cast<int>(band - local_bands.begin());
                    const std::size_t band_index = ModuleBase::matrix_index(ik, ic, nbands_local);
                    const std::size_t local_index = band_index * norbitals_local + ip;
                    span[offset + (*band - ib)] = weights[local_index];
                }
            }
            offset += length;
        }
#ifdef __MPI
        Parallel_Common::reduce_data_to_root(span.data(), count, MPI_COMM_WORLD, 0);
#endif
        if (root)
        {
            for (int offset = 0; offset < count;)
            {
                const std::size_t pos = begin + offset;
                const int ib = pos % nbands;
                const std::size_t row = pos / nbands;
                const int orbital = row / nks;
                const int ik = row % nks;
                const int length = std::min(nbands - ib, count - offset);
                if (ik == 0 && ib == 0)
                {
                    write_orbital_header(out, ucell, orbital, npol);
                }
                for (int j = 0; j < length; ++j)
                {
                    out << std::setw(13) << span[offset + j];
                }
                if (ib + length == nbands)
                {
                    out << '\n';
                    if (ik + 1 == nks)
                    {
                        out << "</data>\n</orbital>\n";
                    }
                }
                offset += length;
            }
        }
        begin += count;
    }
}

} // namespace

template <typename TK>
void ModuleIO::write_proj_band_lcao(
    const psi::Psi<TK>* psi,
    const Parallel_Orbitals& pv,
    const elecstate::ElecState* pelec,
    const K_Vectors& kv,
    const UnitCell& ucell,
    hamilt::Hamilt<TK>* p_ham,
    const int istep,
    const int out_app_flag, nscf_window::State<TK>* window)
{
    ModuleBase::TITLE("ModuleIO", "write_proj_band_lcao");
    ModuleBase::timer::start("ModuleIO", "write_proj_band_lcao");

    const bool gamma = std::is_same<TK, double>::value;
    GlobalV::ofs_running << "\n";
    GlobalV::ofs_running << " >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n";
    GlobalV::ofs_running << " |                                                                    |\n";
    GlobalV::ofs_running << (gamma
        ? " |          #Print out projected bands (psi in double)#               |\n"
        : " |     #Print out projected bands (psi in std::complex<double>)#      |\n");
    GlobalV::ofs_running << " |                                                                    |\n";
    GlobalV::ofs_running << " <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n\n";

    const int nspin = PARAM.inp.nspin;
    const int nspin0 = nspin == 2 ? 2 : 1;
    const int npol = nspin == 4 ? 2 : 1;
    const int nlocal = PARAM.globalv.nlocal;
    const int norbitals = nlocal / npol;
    const int nbands = PARAM.inp.nbands;
    const int nks = kv.get_nkstot() / nspin0;
    const Parallel_Blkcyclic& grid = pv.para_2d();
    const bool root = GlobalV::MY_RANK == 0;

    // The two spinor rows of an orbital may belong to different MPI ranks.
    std::vector<int> local_orbital(norbitals, -1);
    int norbitals_local = 0;
    for (int ir = 0; ir < grid.nrloc(); ++ir)
    {
        const int orbital = grid.irglb(ir) / npol;
        if (local_orbital[orbital] == -1)
        {
            local_orbital[orbital] = norbitals_local++;
        }
    }
    std::vector<int> local_bands;
    for (int ic = 0; ic < grid.ncloc(); ++ic)
    {
        const int ib = grid.icglb(ic);
        if (ib < nbands)
        {
            local_bands.push_back(ib);
        }
    }
    const int nbands_local = static_cast<int>(local_bands.size());
    const int sc_size = std::max(1, grid.nrloc());
    std::vector<TK> sc(sc_size);

    for (int is = 0; is < nspin0; ++is)
    {
        // Local (k, band, orbital) projection data, one spin channel at a time.
        const int spin_nks = gamma ? 1 : nks;
        const std::size_t local_size = ModuleBase::matrix_size(norbitals_local, nbands_local) * spin_nks;
        std::vector<double> weights(local_size);
        for (int ik = 0; ik < spin_nks; ++ik)
        {
            const int ik_spin = gamma ? is : is * nks + ik;
            const TK* sk = overlap(p_ham, ik_spin, nspin);
            nscf_window::select(psi,window,ik_spin);
            const TK* c = psi->get_pointer();
            for (int ib = 0; ib < nbands; ++ib)
            {
                project_band(sk, c, sc.data(), nlocal, ib, grid);
                const int ic = grid.icloc(ib);
                if (ic < 0)
                {
                    continue;
                }
                for (int ir = 0; ir < grid.nrloc(); ++ir)
                {
                    const int row = grid.irglb(ir);
                    const int ip = local_orbital[row / npol];
                    const std::size_t band_index = ModuleBase::matrix_index(ik, ic, nbands_local);
                    const std::size_t local_index = band_index * norbitals_local + ip;
                    const TK coefficient = psi[0](ic, ir);
                    const double w = orbital_weight(sc[ir], coefficient);
                    // Sum a co-located spinor pair once; split pairs meet in the reduction.
                    // Assign the first component directly, preserving its signed zero.
                    if (npol == 2 && row % npol != 0 && grid.irloc(row - 1) >= 0)
                    {
                        weights[local_index] += w;
                    }
                    else
                    {
                        weights[local_index] = w;
                    }
                }
            }
        }

        std::ofstream out;
        if (root)
        {
            std::stringstream filename;
            filename << PARAM.globalv.global_out_dir << "pbands" << is + 1;
            if (out_app_flag == 2)
            {
                filename << "g" << istep + 1;
            }
            filename << ".xml";
            const std::string path = filename.str();
            ModuleIO::write_notice(GlobalV::ofs_running, "Projected bands", path);
            out.open(path.c_str());
            out << "<pband>\n<!-- Ionic_Step " << istep + 1 << " -->\n";
            out << "<nspin>" << nspin << "</nspin>\n";
            out << "<norbitals>" << std::setw(2) << norbitals << "</norbitals>\n";
            out << "<band_structure nkpoints=\"" << nks << "\" nbands=\"" << nbands << "\" units=\"eV\">\n";
            for (int ik = 0; ik < spin_nks; ++ik)
            {
                for (int ib = 0; ib < nbands; ++ib)
                {
                    out << " " << pelec->ekb(is * nks + ik, ib) * ModuleBase::Ry_to_eV;
                }
                out << '\n';
            }
            out << "</band_structure>\n";
        }
        write_weights(out, root, ucell, npol, norbitals, spin_nks, nbands, local_orbital,
                      norbitals_local, local_bands, weights);
        if (root)
        {
            out << "</pband>\n";
        }
    }

    ModuleBase::timer::end("ModuleIO", "write_proj_band_lcao");
}

template void ModuleIO::write_proj_band_lcao<double>(
    const psi::Psi<double>*, const Parallel_Orbitals&, const elecstate::ElecState*,
    const K_Vectors&, const UnitCell&, hamilt::Hamilt<double>*, int, int, nscf_window::State<double>*);

template void ModuleIO::write_proj_band_lcao<std::complex<double>>(
    const psi::Psi<std::complex<double>>*, const Parallel_Orbitals&, const elecstate::ElecState*,
    const K_Vectors&, const UnitCell&, hamilt::Hamilt<std::complex<double>>*, int, int, nscf_window::State<std::complex<double>>*);

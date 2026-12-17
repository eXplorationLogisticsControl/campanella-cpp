#include "campanella.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

#include "SpiceUsr.h"

namespace campanella {
namespace {

void spice_errors_return() {
    SpiceChar action[] = "RETURN";
    erract_c("SET", sizeof(action), action);
    SpiceChar report[] = "NONE";
    errprt_c("SET", sizeof(report), report);
}

void spice_throw_if_failed() {
    if (!failed_c()) {
        return;
    }
    SpiceChar msg[1841];
    getmsg_c("LONG", sizeof(msg), msg);
    reset_c();
    throw std::runtime_error(msg);
}

}  // namespace

void init_spice() {
    spice_errors_return();
}

void furnsh(const std::string& path) {
    init_spice();
    furnsh_c(path.c_str());
    spice_throw_if_failed();
}

double str2et(const std::string& utc) {
    SpiceDouble et = 0.0;
    str2et_c(utc.c_str(), &et);
    spice_throw_if_failed();
    return static_cast<double>(et);
}

std::array<double, 6> spkezr(const std::string& target,
                             double et,
                             const std::string& frame,
                             const std::string& abcorr,
                             const std::string& observer) {
    SpiceDouble state[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    SpiceDouble lt = 0.0;
    spkezr_c(target.c_str(), static_cast<SpiceDouble>(et),
             frame.c_str(), abcorr.c_str(), observer.c_str(),
             state, &lt);
    spice_throw_if_failed();
    return {state[0], state[1], state[2], state[3], state[4], state[5]};
}

std::vector<double> bodvrd(const std::string& name, const std::string& item, int maxn) {
    if (maxn <= 0) {
        throw std::invalid_argument("bodvrd: maxn must be positive");
    }
    std::vector<SpiceDouble> values(static_cast<std::size_t>(maxn), 0.0);
    SpiceInt dim = 0;
    bodvrd_c(name.c_str(), item.c_str(), static_cast<SpiceInt>(maxn), &dim, values.data());
    spice_throw_if_failed();
    if (dim <= 0) {
        throw std::runtime_error("bodvrd: no values for " + name + "/" + item);
    }
    return std::vector<double>(values.begin(), values.begin() + dim);
}

int spk_open(const std::string& path) {
    std::remove(path.c_str());  // spkopn_c will not overwrite
    SpiceInt handle = 0;
    spkopn_c(path.c_str(), path.c_str(), 0, &handle);
    spice_throw_if_failed();
    return static_cast<int>(handle);
}

void spk_close(int handle) {
    spkcls_c(static_cast<SpiceInt>(handle));
    spice_throw_if_failed();
}

void spk_write_type13(int handle, int body, int center, const std::string& frame,
                      const std::string& segid, int degree,
                      const std::vector<std::array<double, 6>>& states,
                      const std::vector<double>& epochs) {
    const std::size_t n = states.size();
    if (n < 2 || epochs.size() != n) {
        throw std::invalid_argument("spk_write_type13: need >= 2 states with matching epochs");
    }
    if (degree < 1 || degree > 27 || degree % 2 == 0) {
        throw std::invalid_argument("spk_write_type13: degree must be odd and in [1, 27]");
    }
    if (n < static_cast<std::size_t>((degree + 1) / 2)) {
        throw std::invalid_argument("spk_write_type13: too few states for degree");
    }
    for (std::size_t i = 1; i < n; ++i) {
        if (!(epochs[i] > epochs[i - 1])) {
            throw std::invalid_argument("spk_write_type13: epochs must be strictly increasing");
        }
    }
    std::vector<SpiceDouble> flat(6 * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (int j = 0; j < 6; ++j) flat[6 * i + static_cast<std::size_t>(j)] = states[i][j];
    }
    std::vector<SpiceDouble> ets(epochs.begin(), epochs.end());
    const auto* states_ptr = reinterpret_cast<const SpiceDouble(*)[6]>(flat.data());
    spkw13_c(static_cast<SpiceInt>(handle), static_cast<SpiceInt>(body),
             static_cast<SpiceInt>(center), frame.c_str(),
             static_cast<SpiceDouble>(epochs.front()), static_cast<SpiceDouble>(epochs.back()),
             segid.c_str(), static_cast<SpiceInt>(degree),
             static_cast<SpiceInt>(n), states_ptr, ets.data());
    spice_throw_if_failed();
}

}  // namespace campanella

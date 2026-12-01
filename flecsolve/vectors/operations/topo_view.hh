/*
© 2025. Triad National Security, LLC. All rights reserved.

This program was produced under U.S. Government contract
89233218CNA000001 for Los Alamos National Laboratory (LANL), which is
operated by Triad National Security, LLC for the U.S. Department of
Energy/National Nuclear Security Administration. All rights in the
program are reserved by Triad National Security, LLC, and the U.S.
Department of Energy/National Nuclear Security Administration. The
Government is granted for itself and others acting on its behalf a
nonexclusive, paid-up, irrevocable worldwide license in this material
to reproduce, prepare. derivative works, distribute copies to the
public, perform publicly and display publicly, and to permit others
to do so.
*/
#ifndef FLECSI_LINALG_VECTORS_OPERATIONS_TOPO_VIEW_HH
#define FLECSI_LINALG_VECTORS_OPERATIONS_TOPO_VIEW_HH

#include "flecsolve/util/future.hh"
#include "flecsolve/util/traits.hh"
#include "flecsolve/vectors/data/topo_view.hh"
#include "topo_tasks.hh"

namespace flecsolve::vec::ops {

template<class Data>
struct topo_view {
	using topo_t = typename Data::topo_t;
	using scalar = typename Data::scalar;
	static constexpr auto space = Data::space;
	using real = typename num_traits<scalar>::real;
	using len_t = flecsi::util::id;

	using vec_data = Data;

	using tasks = topo_tasks<vec_data, scalar, len_t>;

	static flecsi::scheduler & scheduler() {
		return *flecsi::scheduler::instance;
	}

	template<class Other>
	static void copy(const Other & x, vec_data & z) {
		static_assert(
			std::is_same_v<typename Other::topo_t, typename vec_data::topo_t>);
		static_assert(Other::space == vec_data::space);
		scheduler()
			.execute<tasks::template copy<
				typename Other::template acc_all<flecsi::ro>>>(
				flecsi::exec::on, x.topo(), z.ref(), x.ref());
	}

	static void zero(vec_data & x) {
		set_to_scalar(scalar(0), x);
	}

	static void set_random(vec_data & x, unsigned seed) {
		scheduler().execute<tasks::set_random>(x.topo(), x.ref(), seed);
	}

	template<class Alpha>
	static void set_to_scalar(Alpha alpha, vec_data & x) {
		scheduler().execute<tasks::template set_to_scalar<task_arg_t<Alpha>>>(
			flecsi::exec::on, x.topo(), x.ref(), task_arg(std::move(alpha)));
	}

	template<class Alpha>
	static void scale(Alpha alpha, vec_data & x) {
		scheduler().execute<tasks::template scale_self<task_arg_t<Alpha>>>(
			flecsi::exec::on, x.topo(), x.ref(), task_arg(std::move(alpha)));
	}

	template<class Alpha>
	static void scale(Alpha alpha, const vec_data & x, vec_data & y) {
		flog_assert(x.fid() != y.fid(),
		            "scale operation: vector data cannot be the same");
		scheduler().execute<tasks::template scale<task_arg_t<Alpha>>>(
			flecsi::exec::on,
			x.topo(),
			x.ref(),
			y.ref(),
			task_arg(std::move(alpha)));
	}

	static void add(const vec_data & x, const vec_data & y, vec_data & z) {
		if (x.fid() == z.fid()) {
			scheduler().execute<tasks::add_self>(
				flecsi::exec::on, z.topo(), z.ref(), y.ref());
		}
		else if (y.fid() == z.fid()) {
			scheduler().execute<tasks::add_self>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref());
		}
		else {
			scheduler().execute<tasks::add>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref(), y.ref());
		}
	}

	static void subtract(const vec_data & x, const vec_data & y, vec_data & z) {
		if (x.fid() == z.fid()) {
			scheduler().execute<tasks::template subtract_self<true>>(
				flecsi::exec::on, z.topo(), z.ref(), y.ref());
		}
		else if (y.fid() == z.fid()) {
			scheduler().execute<tasks::template subtract_self<false>>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref());
		}
		else {
			scheduler().execute<tasks::subtract>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref(), y.ref());
		}
	}

	static void multiply(const vec_data & x, const vec_data & y, vec_data & z) {
		if (z.fid() == x.fid()) {
			scheduler().execute<tasks::multiply_self>(
				flecsi::exec::on, z.topo(), z.ref(), y.ref());
		}
		else if (z.fid() == y.fid()) {
			scheduler().execute<tasks::multiply_self>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref());
		}
		else {
			scheduler().execute<tasks::multiply>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref(), y.ref());
		}
	}

	static void divide(const vec_data & x, const vec_data & y, vec_data & z) {
		if (z.fid() == x.fid()) {
			scheduler().execute<tasks::template divide_self<true>>(
				flecsi::exec::on, z.topo(), z.ref(), y.ref());
		}
		else if (z.fid() == y.fid()) {
			scheduler().execute<tasks::template divide_self<false>>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref());
		}
		else {
			scheduler().execute<tasks::divide>(
				flecsi::exec::on, z.topo(), z.ref(), x.ref(), y.ref());
		}
	}

	static void reciprocal(const vec_data & x, vec_data & y) {
		if (x.fid() == y.fid()) {
			scheduler().execute<tasks::reciprocal_self>(
				flecsi::exec::on, y.topo(), y.ref());
		}
		else {
			scheduler().execute<tasks::reciprocal>(
				flecsi::exec::on, y.topo(), y.ref(), x.ref());
		}
	}

	template<class Alpha, class Beta>
	static void linear_sum(Alpha alpha,
	                       const vec_data & x,
	                       Beta beta,
	                       const vec_data & y,
	                       vec_data & z) {
		using alpha_t = task_arg_t<Alpha>;
		using beta_t = task_arg_t<Beta>;
		if (z.fid() == x.fid()) {
			scheduler()
				.execute<tasks::template linear_sum_self<true, alpha_t, beta_t>>(
					flecsi::exec::on,
					z.topo(),
					z.ref(),
					y.ref(),
					task_arg(std::move(alpha)),
					task_arg(std::move(beta)));
		}
		else if (z.fid() == y.fid()) {
			scheduler()
				.execute<tasks::template linear_sum_self<false, alpha_t, beta_t>>(
					flecsi::exec::on,
					z.topo(),
					z.ref(),
					x.ref(),
					task_arg(std::move(alpha)),
					task_arg(std::move(beta)));
		}
		else {
			scheduler().execute<tasks::template linear_sum<alpha_t, beta_t>>(
				flecsi::exec::on,
				z.topo(),
				z.ref(),
				task_arg(std::move(alpha)),
				x.ref(),
				task_arg(std::move(beta)),
				y.ref());
		}
	}

	template<class Alpha>
	static void
	axpy(Alpha alpha, const vec_data & x, const vec_data & y, vec_data & z) {
		using alpha_t = task_arg_t<Alpha>;
		if (z.fid() == x.fid()) {
			scheduler().execute<tasks::template axpy_self<true, alpha_t>>(
				flecsi::exec::on,
				z.topo(),
				z.ref(),
				y.ref(),
				task_arg(std::move(alpha)));
		}
		else if (z.fid() == y.fid()) {
			scheduler().execute<tasks::template axpy_self<false, alpha_t>>(
				flecsi::exec::on,
				z.topo(),
				z.ref(),
				x.ref(),
				task_arg(std::move(alpha)));
		}
		else {
			scheduler().execute<tasks::template axpy<alpha_t>>(
				flecsi::exec::on,
				z.topo(),
				z.ref(),
				task_arg(std::move(alpha)),
				x.ref(),
				y.ref());
		}
	}

	template<class Alpha, class Beta>
	static void axpby(Alpha alpha, Beta beta, const vec_data & x, vec_data & z) {
		scheduler()
			.execute<tasks::template axpby<task_arg_t<Alpha>, task_arg_t<Beta>>>(
				flecsi::exec::on,
				z.topo(),
				z.ref(),
				x.ref(),
				task_arg(std::move(alpha)),
				task_arg(std::move(beta)));
	}

	static void abs(const vec_data & x, vec_data & y) {
		if (y.fid() == x.fid()) {
			scheduler().execute<tasks::abs_self>(
				flecsi::exec::on, y.topo(), y.ref());
		}
		else {
			scheduler().execute<tasks::abs>(
				flecsi::exec::on, y.topo(), y.ref(), x.ref());
		}
	}

	template<class Alpha>
	static void add_scalar(const vec_data & x, Alpha alpha, vec_data & y) {
		using alpha_t = task_arg_t<Alpha>;
		if (x.fid() == y.fid()) {
			scheduler().execute<tasks::template add_scalar_self<alpha_t>>(
				flecsi::exec::on, y.topo(), y.ref(), task_arg(std::move(alpha)));
		}
		else {
			scheduler().execute<tasks::template add_scalar<alpha_t>>(
				flecsi::exec::on,
				y.topo(),
				y.ref(),
				x.ref(),
				task_arg(std::move(alpha)));
		}
	}

	static auto min(const vec_data & x) {
		return scheduler().reduce<tasks::local_min, flecsi::exec::fold::min>(
			flecsi::exec::on, x.topo(), x.ref());
	}

	static auto max(const vec_data & y) {
		return scheduler().reduce<tasks::local_max, flecsi::exec::fold::max>(
			flecsi::exec::on, y.topo(), y.ref());
	}

	template<unsigned short p>
	static auto lp_norm_local(const vec_data & x) {
		if constexpr (p == 1) {
			return scheduler()
			    .reduce<tasks::l1_norm_local, flecsi::exec::fold::sum>(
					flecsi::exec::on, x.topo(), x.ref());
		}
		else if constexpr (p == 2) {
			return scheduler()
			    .reduce<tasks::l2_norm_local, flecsi::exec::fold::sum>(
					flecsi::exec::on, x.topo(), x.ref());
		}
		else {
			return scheduler()
			    .reduce<tasks::lp_norm_local, flecsi::exec::fold::sum>(
					flecsi::exec::on, x.topo(), x.ref(), p);
		}
	}

	template<unsigned short p>
	static auto lp_norm(const vec_data & x) {
		auto fut = lp_norm_local<p>(x);
		if constexpr (p == 1) {
			return fut;
		}
		else if constexpr (p == 2) {
			return future_transform([](auto v) { return std::sqrt(v); },
			                        std::move(fut));
		}
		else {
			return future_transform([](auto v) { return std::pow(v, 1. / p); },
			                        std::move(fut));
		}
	}

	static auto inf_norm(const vec_data & x) {
		return scheduler()
		    .reduce<tasks::inf_norm_local, flecsi::exec::fold::max>(
				flecsi::exec::on, x.topo(), x.ref());
	}

	static auto dot(const vec_data & x, const vec_data & y) {
		return scheduler().reduce<tasks::scalar_prod, flecsi::exec::fold::sum>(
			flecsi::exec::on, x.topo(), x.ref(), y.ref());
	}

	static auto global_size(const vec_data & x) {
		return scheduler().reduce<tasks::local_size, flecsi::exec::fold::sum>(
			x.topo());
	}

	static len_t local_size(const vec_data & x) {
		len_t length;
		scheduler().execute<tasks::get_local_size, flecsi::mpi>(x.topo(),
		                                                        &length);
		return length;
	}

	static void dump(std::string_view pre, const vec_data & x) {
		// TODO: update for multiaccessor
		scheduler().execute<tasks::dump>(
			flecsi::exec::on, pre, x.topo(), x.ref());
	}

	template<class F, class... Vecs>
	static constexpr decltype(auto) apply(F && f, Vecs &&... vecs) {
		return std::forward<F>(f)(std::forward<Vecs>(vecs)...);
	}
};

}

#endif

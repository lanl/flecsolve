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
#ifndef FLECSOLVE_UTIL_TRAITS_HH
#define FLECSOLVE_UTIL_TRAITS_HH

#include <complex>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <flecsi/execution.hh>
#include <flecsolve/util/traits.hh>

namespace flecsolve {

// for now, only consider scalar futures
template<class T>
using future = flecsi::future<T, flecsi::exec::launch_type_t::single>;

template<class F, class... Args>
struct future_expr;

namespace detail {
template<class T>
struct is_future : std::false_type {};
template<class T>
struct is_future<future<T>> : std::true_type {};

template<class T>
struct is_future_expr : std::false_type {};
template<class F, class... Args>
struct is_future_expr<future_expr<F, Args...>> : std::true_type {};

/*
  Representation of an expression operand as a FleCSI task argument.
  Futures and plain values are passed unchanged. An expression becomes a
  tuple of its callable followed by its operands' representations: FleCSI
  searches tuple arguments for futures, so every leaf future becomes a
  dependency of the task.
 */
template<class T>
struct task_rep {
	using type = T;
	static type make(T t) { return t; }
};
template<class F, class... Args>
struct task_rep<future_expr<F, Args...>> {
	using type = std::tuple<F, typename task_rep<Args>::type...>;
	static type make(future_expr<F, Args...> e) { return std::move(e.rep); }
};

template<class T>
auto eval(T & t) {
	if constexpr (is_future<T>::value)
		return t.get();
	else
		return t;
}
template<class F, class... Args>
auto eval(std::tuple<F, Args...> & t) {
	return std::apply(
		[](F & f, Args &... args) { return std::invoke(f, eval(args)...); }, t);
}

template<class T>
void wait(T & t) {
	if constexpr (is_future<T>::value) t.wait();
}
template<class F, class... Args>
void wait(std::tuple<F, Args...> & t) {
	std::apply([](F &, Args &... args) { (wait(args), ...); }, t);
}
}

/**
 * A deferred scalar: a callable applied to operands that are futures, other
 * deferred scalars, or plain values.  Operands are not evaluated until get()
 * is called, either on the host or inside the task the expression is passed
 * to.
 */
template<class F, class... Args>
struct future_expr {
	using rep_type = std::tuple<F, typename detail::task_rep<Args>::type...>;
	using value_type = decltype(detail::eval(std::declval<rep_type &>()));

	future_expr(F f, Args... args)
		: rep{std::move(f), detail::task_rep<Args>::make(std::move(args))...} {}

	value_type get() { return detail::eval(rep); }

	void wait() { detail::wait(rep); }

	rep_type rep;
};

/**
 * Defer applying f to the values of args.
 *
 * \return a future_expr whose value is f(args.get()...); plain values in
 *         args are passed to f unchanged
 */
template<class F, class... Args>
auto future_transform(F f, Args... args) {
	return future_expr<F, Args...>(std::move(f), std::move(args)...);
}

template<class T>
inline constexpr bool is_future_v =
	detail::is_future<T>::value || detail::is_future_expr<T>::value;

/// Type used to pass a scalar, future, or future_expr to a FleCSI task.
template<class T>
using task_arg_t = typename detail::task_rep<T>::type;

/// Convert a scalar, future, or future_expr for passing to a FleCSI task.
template<class T>
task_arg_t<T> task_arg(T t) {
	return detail::task_rep<T>::make(std::move(t));
}

/**
 * Value of a scalar, future, future_expr, or task_arg() result.  Inside a
 * task, use this on parameters of type task_arg_t.
 */
template<class T>
auto resolve(T t) {
	if constexpr (detail::is_future_expr<T>::value)
		return t.get();
	else
		return detail::eval(t);
}

template<class T, class Scalar>
struct is_scalar_or_future_impl : std::false_type {};

template<class T, class Scalar>
struct is_scalar_or_future_impl<future<T>, Scalar>
	: std::bool_constant<std::is_convertible_v<T, Scalar>> {};

template<class F, class... Args, class Scalar>
struct is_scalar_or_future_impl<future_expr<F, Args...>, Scalar>
	: std::bool_constant<std::is_convertible_v<
		  typename future_expr<F, Args...>::value_type,
		  Scalar>> {};

template<class T, class Scalar>
inline constexpr bool is_scalar_or_future_v =
	std::is_convertible_v<T, Scalar> ||
	is_scalar_or_future_impl<T, Scalar>::value;

/*
  Arithmetic on scalar futures.  At least one operand must be a future or
  future_expr; the other may also be an arithmetic or std::complex value.
  Outside the flecsolve namespace, operations on two flecsi::future values
  need a using-declaration (e.g., using flecsolve::operator*), since
  argument-dependent lookup does not search flecsolve for them.
 */
namespace detail {
template<class T>
constexpr bool is_operand_v = is_future_v<T> ||
                              std::is_arithmetic_v<T> ||
                              is_complex_v<T>;

template<class A, class B>
using enable_binary_t =
	std::enable_if_t<(is_future_v<A> || is_future_v<B>) && is_operand_v<A> &&
	                     is_operand_v<B>,
                     bool>;
}

template<class A, class B, detail::enable_binary_t<A, B> = true>
auto operator+(A a, B b) {
	return future_transform(std::plus<>{}, std::move(a), std::move(b));
}

template<class A, class B, detail::enable_binary_t<A, B> = true>
auto operator-(A a, B b) {
	return future_transform(std::minus<>{}, std::move(a), std::move(b));
}

template<class A, class B, detail::enable_binary_t<A, B> = true>
auto operator*(A a, B b) {
	return future_transform(std::multiplies<>{}, std::move(a), std::move(b));
}

template<class A, class B, detail::enable_binary_t<A, B> = true>
auto operator/(A a, B b) {
	return future_transform(std::divides<>{}, std::move(a), std::move(b));
}

template<class A, std::enable_if_t<is_future_v<A>, bool> = true>
auto operator-(A a) {
	return future_transform(std::negate<>{}, std::move(a));
}

}
#endif

// A synchronous single-threaded planner. No callback or robot state survives solve().
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ob = ompl::base;
namespace og = ompl::geometric;
namespace {
using Check = bool (*)(void *, const double *, const double *);
const double *joints(const ob::State *s) {
    return s->as<ob::RealVectorStateSpace::StateType>()->values;
}

class Sweep final : public ob::MotionValidator {
    void *context;
    Check check;
public:
    Sweep(const ob::SpaceInformationPtr &si, void *ctx, Check fn)
        : MotionValidator(si), context(ctx), check(fn) {}
    bool checkMotion(const ob::State *a, const ob::State *b) const override {
        return check(context, joints(a), joints(b));
    }
    bool checkMotion(const ob::State *a, const ob::State *b,
                     std::pair<ob::State *, double> &last) const override {
        if (checkMotion(a, b)) return true;
        // Only the start is known to be valid after a rejected sweep.
        if (last.first) si_->copyState(last.first, a);
        last.second = 0.;
        return false;
    }
};
}

extern "C" size_t fulcrum_ompl_path(unsigned n, const double *lo, const double *hi,
    const double *start, const double *goal, double step, double seconds,
    void *context, Check check, double *out, size_t capacity) noexcept {
    try {
        auto space = std::make_shared<ob::RealVectorStateSpace>(n);
        ob::RealVectorBounds bounds(n);
        for (unsigned j = 0; j < n; ++j) {
            bounds.setLow(j, lo[j]);
            bounds.setHigh(j, hi[j]);
        }
        space->setBounds(bounds);
        og::SimpleSetup setup(space);
        auto si = setup.getSpaceInformation();
        setup.setStateValidityChecker([=](const ob::State *s) {
            return check(context, joints(s), nullptr);
        });
        si->setMotionValidator(std::make_shared<Sweep>(si, context, check));
        ob::ScopedState<> a(space), b(space);
        for (unsigned j = 0; j < n; ++j) {
            a[j] = start[j];
            b[j] = goal[j];
        }
        setup.setStartAndGoalStates(a, b);
        auto planner = std::make_shared<og::RRTConnect>(si);
        planner->setRange(step);
        setup.setPlanner(planner);
        if (setup.solve(seconds) != ob::PlannerStatus::EXACT_SOLUTION) return 0;
        auto &path = setup.getSolutionPath();
        if (path.getStateCount() > capacity) return 0;
        for (size_t i = 0; i < path.getStateCount(); ++i)
            std::copy_n(joints(path.getState(i)), n, out + i * n);
        return path.getStateCount();
    } catch (...) {
        return 0;
    }
}

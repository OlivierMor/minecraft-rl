#pragma once
#include <cstdint>
#include <stdexcept>

namespace mc1218 {

struct Pkt {
    enum Type : uint8_t {
        C_Input,
        C_Move,
        C_Command,
        C_Attack,
        C_Swing,
        C_TickEnd,
        S_MoveRel,
        S_PosSync,
        S_Motion,
        S_Meta,
        S_Attributes,
        S_Equipment,
        S_OwnSlots,
        S_Health,
        S_DamageEvent,
        S_SwingAnim,
        S_Score,
    } type;

    // 16 standalone flags packed into two bytes. Assignment syntax at every
    // call site is unchanged.
    bool kForward : 1, kBack : 1, kLeft : 1, kRight : 1;
    bool kJump : 1, kShift : 1, kSprint : 1;
    bool hasPos : 1, hasLook : 1, onGround : 1, horizontalCollision : 1;
    bool secondaryAction : 1, aboutSelf : 1;
    bool sprinting : 1, crouching : 1, sprintMod : 1;
    double x = 0, y = 0, z = 0;
    float yaw = 0, pitch = 0;

    enum Action : uint8_t { StartSprint, StopSprint };
    uint8_t action = 0;


    int16_t dx = 0, dy = 0, dz = 0;
    int8_t byaw = 0, bpitch = 0;

    int16_t mx = 0, my = 0, mz = 0;

    float health = 0.0f;


    int16_t gearDamage[5] = {0, 0, 0, 0, 0};
    bool gearBroken[5] = {false, false, false, false, false};

    int16_t food = 20;
    float saturation = 5.0f;

    int16_t hits0 = 0, hits1 = 0;
};

class Channel {
public:
    static constexpr int CAP = 32;

    void send(int now, int delayTicks, const Pkt& p) {
        int at = now + delayTicks;
        if (at < lastAt_) at = lastAt_;
        lastAt_ = at;
        if (n_ >= CAP) throw std::runtime_error("mc1218::Channel: in-flight overflow");
        int slot = head_ + n_;
        if (slot >= CAP) slot -= CAP;
        q_[slot].at = at;
        q_[slot].pkt = p;
        ++n_;
    }

    template <class F>
    void drain(int now, F&& handle) {
        while (n_ > 0 && q_[head_].at <= now) {
            // Hand the slot to the handler by reference and retire it after.
            // Copying the packet out cost a full Pkt store per delivery, which
            // showed up as ~19% of Sim::step alongside the send-side store.
            // Retiring after the call keeps the slot alive for its duration; a
            // handler that sends on this same channel writes to slot
            // (head_ + n_) % CAP, which is never the slot being read while
            // n_ < CAP -- and send() already throws on overflow.
            const Pkt& p = q_[head_].pkt;
            handle(p);
            if (++head_ >= CAP) head_ = 0;
            --n_;
        }
    }

    void clear() {
        head_ = 0;
        n_ = 0;
        lastAt_ = 0;
    }

    size_t pending() const { return (size_t)n_; }

private:
    struct Item {
        int at = 0;
        Pkt pkt;
    };
    Item q_[CAP];
    int head_ = 0, n_ = 0, lastAt_ = 0;
};

}

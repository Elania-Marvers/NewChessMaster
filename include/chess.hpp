// Author: Elie Renneson
// Domain model: chess entities, board state and match orchestration.
// This header intentionally exposes a clean and testable API split in:
// - lightweight value objects (Vec2, Piece, Move)
// - entities with inheritance (IEntity / IPiece + piece classes)
// - Board (pure rules / state)
// - Game (turn flow / legality / outcome)

#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace chess {

// ---------------------------------------------------------------------------
// Geometry helper
// ---------------------------------------------------------------------------

/**
 * @brief 2D integer coordinate on the board.
 *
 * @param T Underlying numeric type for row/col.
 *
 * @details
 * We keep coordinates explicit as row/col integers where (0,0) is top-left.
 * This makes move generation predictable and aligns well with both algebraic
 * conversion and direct array indexing.
 */
template <typename T>
struct Vec2 {
    T row{};
    T col{};

    /**
     * @brief Equality operator.
     *
     * @param rhs Coordinate to compare against.
     * @return true if both row and column are equal.
     */
    bool operator==(const Vec2& rhs) const { return row == rhs.row && col == rhs.col; }

    /**
     * @brief Non-equality operator.
     *
     * @param rhs Coordinate to compare against.
     * @return true if either row or column differ.
     */
    bool operator!=(const Vec2& rhs) const { return !(*this == rhs); }
};

constexpr int kBoardSide = 8;

// ---------------------------------------------------------------------------
// Chess primitives
// ---------------------------------------------------------------------------

/**
 * @brief Player side.
 */
enum class Side {
    White,
    Black
};

/**
 * @brief Opposite side helper.
 *
 * @param side Current side.
 * @return The other side.
 */
inline Side opposite(Side side) { return side == Side::White ? Side::Black : Side::White; }

/**
 * @brief Piece categories recognized by the engine.
 */
enum class PieceKind {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King
};

/**
 * @brief Immutable piece token used by the board.
 */
struct Piece {
    PieceKind kind{};
    Side side{};

    bool operator==(const Piece& other) const { return kind == other.kind && side == other.side; }
    bool operator!=(const Piece& other) const { return !(*this == other); }
};

/**
 * @brief Move from one square to another square.
 */
struct Move {
    Vec2<int> from{};
    Vec2<int> to{};

    bool operator==(const Move& other) const { return from == other.from && to == other.to; }
    bool operator!=(const Move& other) const { return !(*this == other); }
};

// ---------------------------------------------------------------------------
// Entities / inheritance
// ---------------------------------------------------------------------------

/**
 * @brief Generic root object for debuggability and potential future metadata.
 */
class IEntity {
public:
    virtual ~IEntity() = default;

    /**
     * @brief Human readable entity label.
     *
     * @return Friendly name.
     */
    virtual std::string label() const = 0;
};

/**
 * @brief Piece interface used to plug custom variants easily.
 */
class IPiece : public IEntity {
public:
    virtual ~IPiece() = default;

    /**
     * @brief Static piece category.
     */
    virtual PieceKind kind() const = 0;

    /**
     * @brief Static evaluation value (centipawns style scale).
     */
    virtual int value() const = 0;

    /**
     * @brief Upper-case symbol used for serialization and logs.
     */
    virtual char notation() const = 0;

    std::string label() const override {
        switch (kind()) {
            case PieceKind::Pawn: return "Pawn";
            case PieceKind::Knight: return "Knight";
            case PieceKind::Bishop: return "Bishop";
            case PieceKind::Rook: return "Rook";
            case PieceKind::Queen: return "Queen";
            case PieceKind::King: return "King";
        }
        return "Unknown";
    }
};

/**
 * @brief Template base piece for simple inheritance and fixed static properties.
 *
 * @tparam Derived Concrete piece type exposing:
 *  - kKind
 *  - kValue
 *  - kNotation
 */
template <typename Derived>
class PieceBase : public IPiece {
public:
    int value() const override { return Derived::kValue; }
    char notation() const override { return Derived::kNotation; }
};

class PawnPiece : public PieceBase<PawnPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::Pawn;
    static constexpr int kValue = 100;
    static constexpr char kNotation = 'P';
    PieceKind kind() const override { return kKind; }
};

class KnightPiece : public PieceBase<KnightPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::Knight;
    static constexpr int kValue = 320;
    static constexpr char kNotation = 'N';
    PieceKind kind() const override { return kKind; }
};

class BishopPiece : public PieceBase<BishopPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::Bishop;
    static constexpr int kValue = 330;
    static constexpr char kNotation = 'B';
    PieceKind kind() const override { return kKind; }
};

class RookPiece : public PieceBase<RookPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::Rook;
    static constexpr int kValue = 500;
    static constexpr char kNotation = 'R';
    PieceKind kind() const override { return kKind; }
};

class QueenPiece : public PieceBase<QueenPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::Queen;
    static constexpr int kValue = 900;
    static constexpr char kNotation = 'Q';
    PieceKind kind() const override { return kKind; }
};

class KingPiece : public PieceBase<KingPiece> {
public:
    static constexpr PieceKind kKind = PieceKind::King;
    static constexpr int kValue = 20'000;
    static constexpr char kNotation = 'K';
    PieceKind kind() const override { return kKind; }
};

/**
 * @brief Centralized access to piece metadata.
 *
 * @param kind Piece kind requested.
 * @return Read-only prototype object.
 */
class PieceRegistry {
public:
    static const IPiece& get(PieceKind kind);
};

// ---------------------------------------------------------------------------
// Board
// ---------------------------------------------------------------------------

/**
 * @brief Board is the lowest layer containing only piece placement and move
 *        generation primitives (no turn/outcome policy).
 */
class Board {
public:
    using Square = Vec2<int>;
    using Row = std::array<std::optional<Piece>, kBoardSide>;
    using Grid = std::array<Row, kBoardSide>;

    /**
     * @brief Builds a board in standard initial chess setup.
     */
    Board();

    /**
     * @brief Resets the board to the initial arrangement.
     */
    void reset();

    /**
     * @brief Empties every square.
     */
    void clear();

    /**
     * @brief Checks if a coordinate is inside the board bounds.
     *
     * @param square Coordinate to test.
     * @return true if 0 <= row,col < 8.
     */
    bool isInside(const Square& square) const;

    /**
     * @brief Returns the piece on a square if one exists.
     *
     * @param square Query coordinate.
     * @return optional piece.
     */
    std::optional<Piece> pieceAt(const Square& square) const;

    /**
     * @brief Returns true if the coordinate is empty.
     */
    bool isEmpty(const Square& square) const;

    /**
     * @brief Returns all pseudo-legal moves for one square.
     *
     * Pseudo-legal means piece movement is respected, but does not test
     * whether the current king becomes exposed.
     *
     * @param square Origin square.
     * @return Candidate moves.
     */
    std::vector<Move> pseudoLegalMovesFrom(const Square& square) const;

    /**
     * @brief Applies a move after assuming caller checked legality.
     */
    void applyUnchecked(const Move& move);

    /**
     * @brief Applies a move with minimal structural validation.
     *
     * @param move Move to apply.
     * @return true when coordinates are valid and an origin piece exists.
     */
    bool apply(const Move& move);

    /**
     * @brief Compact FEN-like serialization used by AI training/state keys.
     */
    std::string toStateKey(Side sideToPlay) const;

    /**
     * @brief Converts board coordinate to algebraic token (a1..h8).
     */
    std::string toAlgebraic(const Square& square) const;

    /**
     * @brief Converts move to algebraic short token (e2e4).
     */
    std::string moveToAlgebraic(const Move& move) const;

    /**
     * @brief Parses short move text (e2e4).
     *
     * @param text Algebraic token.
     * @return optional parsed move.
     */
    std::optional<Move> moveFromAlgebraic(const std::string& text) const;

    /**
     * @brief Read-only board grid for rendering and diagnostics.
     */
    const Grid& grid() const;

private:
    Grid cells_{};

    /**
     * @brief Validate directional path for rook/bishop/queen traversals.
     */
    bool isPathClear(const Square& from, const Square& to) const;

    /**
     * @brief Collects line moves until edge or first occupied square.
     */
    std::vector<Move> collectSlidingMoves(const Square& from, int dRow, int dCol) const;
};

// ---------------------------------------------------------------------------
// Game orchestration
// ---------------------------------------------------------------------------

/**
 * @brief High-level match controller with turn + check/checkmate/stalemate rules.
 */
class Game {
public:
    enum class Outcome {
        InProgress,
        WhiteWin,
        BlackWin,
        Draw
    };

    /**
     * @brief Starts a fresh game (white to move).
     */
    Game();

    /**
     * @brief Restores initial board and resets turn/outcome.
     */
    void reset();

    /**
     * @brief Mutable board access for UI and AI simulation.
     */
    Board& board();

    /**
     * @brief Immutable board access for UI and AI simulation.
     */
    const Board& board() const;

    /**
     * @brief Reads current side to play.
     */
    Side turn() const;

    /**
     * @brief Force side for tests/replays.
     */
    void setTurn(Side side);

    /**
     * @brief Returns legal moves for a piece on a specific square.
     *
     * @param square Source square.
     * @return legal moves filtered from king safety.
     */
    std::vector<Move> legalMovesFrom(const Vec2<int>& square) const;

    /**
     * @brief Checks if a move is legal in the current game context.
     */
    bool isLegalMove(const Move& move) const;

    /**
     * @brief Plays a legal move, switches turn and updates outcome.
     */
    bool play(const Move& move);

    /**
     * @brief Returns whether @p side king is attacked.
     */
    bool isInCheck(Side side) const;

    /**
     * @brief Returns whether @p side is checkmated.
     */
    bool isCheckmate(Side side) const;

    /**
     * @brief Returns whether @p side has no legal move without being in check.
     */
    bool isStalemate(Side side) const;

    /**
     * @brief True when white win / black win / draw is reached.
     */
    bool isFinished() const;

    /**
     * @brief Returns outcome.
     */
    Outcome outcome() const;

    /**
     * @brief One-line status string used by HUD/debug.
     */
    std::string statusText() const;

    /**
     * @brief Enumerates all legal moves for one side.
     */
    std::vector<Move> allLegalMoves(Side side) const;

    /**
     * @brief Generic helper for iterating legal moves.
     */
    template <typename TAction>
    void forEachLegalMove(const Vec2<int>& square, TAction&& action) const {
        for (const auto& move : legalMovesFrom(square)) {
            action(move);
        }
    }

private:
    /**
     * @brief Returns true when @p square is attacked by @p bySide.
     */
    bool isSquareAttacked(const Vec2<int>& square, Side bySide) const;

    /**
     * @brief Finds king coordinates for a given side.
     */
    Vec2<int> findKing(Side side) const;

    /**
     * @brief Returns whether move would expose @p movingSide king.
     */
    bool wouldExposeKing(const Move& move, Side movingSide) const;

    Board board_{};
    Side turn_{Side::White};
    Outcome outcome_{Outcome::InProgress};
};

} // namespace chess

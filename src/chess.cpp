#include "chess.hpp"

#include <cctype>
#include <stdexcept>

namespace chess {

// ---------------------------------------------------------------------------
// Piece registry
// ---------------------------------------------------------------------------

/**
 * @brief Returns a singleton prototype for the requested kind.
 *
 * The function centralizes symbol/value/lookups. The returned references are
 * guaranteed stable for the life of the process.
 */
const IPiece& PieceRegistry::get(PieceKind kind) {
    static const PawnPiece pawn;
    static const KnightPiece knight;
    static const BishopPiece bishop;
    static const RookPiece rook;
    static const QueenPiece queen;
    static const KingPiece king;

    switch (kind) {
        case PieceKind::Pawn: return pawn;
        case PieceKind::Knight: return knight;
        case PieceKind::Bishop: return bishop;
        case PieceKind::Rook: return rook;
        case PieceKind::Queen: return queen;
        case PieceKind::King: return king;
    }

    return queen;
}

// ---------------------------------------------------------------------------
// Board lifecycle
// ---------------------------------------------------------------------------

/**
 * @brief Builds a standard board by delegating to reset().
 */
Board::Board() {
    reset();
}

/**
 * @brief Clears all pieces and repopulates the classic chess starting layout.
 */
void Board::reset() {
    clear();

    auto placeBackRank = [this](int row, Side side) {
        cells_[row][0] = Piece{PieceKind::Rook, side};
        cells_[row][1] = Piece{PieceKind::Knight, side};
        cells_[row][2] = Piece{PieceKind::Bishop, side};
        cells_[row][3] = Piece{PieceKind::Queen, side};
        cells_[row][4] = Piece{PieceKind::King, side};
        cells_[row][5] = Piece{PieceKind::Bishop, side};
        cells_[row][6] = Piece{PieceKind::Knight, side};
        cells_[row][7] = Piece{PieceKind::Rook, side};
    };

    placeBackRank(0, Side::Black);
    placeBackRank(7, Side::White);

    for (int col = 0; col < kBoardSide; ++col) {
        cells_[1][col] = Piece{PieceKind::Pawn, Side::Black};
        cells_[6][col] = Piece{PieceKind::Pawn, Side::White};
    }
}

/**
 * @brief Removes all pieces from all squares.
 */
void Board::clear() {
    for (auto& row : cells_) {
        for (auto& square : row) {
            square.reset();
        }
    }
}

/**
 * @brief Checks bounds in O(1).
 */
bool Board::isInside(const Square& square) const {
    return square.row >= 0 && square.row < kBoardSide &&
           square.col >= 0 && square.col < kBoardSide;
}

/**
 * @brief Returns optional piece for safe read access.
 */
std::optional<Piece> Board::pieceAt(const Square& square) const {
    if (!isInside(square)) {
        return std::nullopt;
    }
    return cells_[square.row][square.col];
}

/**
 * @brief Returns true if square is either out of bounds or empty.
 */
bool Board::isEmpty(const Square& square) const {
    const auto piece = pieceAt(square);
    return !piece.has_value();
}

/**
 * @brief Checks empty path between two squares for sliding moves.
 *
 * The from square itself is excluded; the to square is allowed if enemy occupied.
 */
bool Board::isPathClear(const Square& from, const Square& to) const {
    const int dRow = (to.row > from.row) ? 1 : (to.row < from.row ? -1 : 0);
    const int dCol = (to.col > from.col) ? 1 : (to.col < from.col ? -1 : 0);

    Square current{from.row + dRow, from.col + dCol};
    while (current != to) {
        if (!isInside(current) || pieceAt(current).has_value()) {
            return false;
        }
        current.row += dRow;
        current.col += dCol;
    }
    return true;
}

/**
 * @brief Scans one direction and collects pseudo-legal sliding targets.
 */
std::vector<Move> Board::collectSlidingMoves(const Square& from, int dRow, int dCol) const {
    std::vector<Move> moves;

    Square current{from.row + dRow, from.col + dCol};
    while (isInside(current)) {
        const auto targetPiece = pieceAt(current);
        if (!targetPiece.has_value()) {
            moves.push_back({from, current});
            current.row += dRow;
            current.col += dCol;
            continue;
        }

        // Stop at first occupied square.
        // Occupied square can be capture-only if enemy; own piece is blocked.
        const auto& origin = pieceAt(from);
        if (origin.has_value() && targetPiece->side != origin->side) {
            moves.push_back({from, current});
        }
        break;
    }

    return moves;
}

/**
 * @brief Enumerates pseudo-legal moves by piece movement rules.
 */
std::vector<Move> Board::pseudoLegalMovesFrom(const Square& square) const {
    std::vector<Move> moves;
    const auto piece = pieceAt(square);
    if (!piece.has_value()) {
        return moves;
    }

    const auto pushTarget = [&](const Square& target) {
        if (!isInside(target)) {
            return;
        }
        const auto occupant = pieceAt(target);
        if (!occupant.has_value() || occupant->side != piece->side) {
            moves.push_back({square, target});
        }
    };

    switch (piece->kind) {
        case PieceKind::Pawn: {
            const int forward = piece->side == Side::White ? -1 : 1;
            const int startRow = piece->side == Side::White ? 6 : 1;

            const Square oneStep{square.row + forward, square.col};
            if (isInside(oneStep) && isEmpty(oneStep)) {
                moves.push_back({square, oneStep});

                const Square twoStep{square.row + 2 * forward, square.col};
                if (square.row == startRow && isInside(twoStep) && isEmpty(twoStep)) {
                    moves.push_back({square, twoStep});
                }
            }

            for (int dCol : {-1, 1}) {
                const Square capture{square.row + forward, square.col + dCol};
                if (!isInside(capture)) {
                    continue;
                }
                const auto victim = pieceAt(capture);
                if (victim.has_value() && victim->side != piece->side) {
                    moves.push_back({square, capture});
                }
            }
            break;
        }

        case PieceKind::Knight: {
            constexpr int offsets[8][2] = {
                {-2, -1}, {-2, 1}, {-1, -2}, {-1, 2},
                {1, -2}, {1, 2}, {2, -1}, {2, 1},
            };
            for (const auto& offset : offsets) {
                pushTarget({square.row + offset[0], square.col + offset[1]});
            }
            break;
        }

        case PieceKind::Bishop:
        case PieceKind::Rook:
        case PieceKind::Queen: {
            std::vector<std::pair<int, int>> dirs;
            if (piece->kind == PieceKind::Bishop || piece->kind == PieceKind::Queen) {
                dirs.emplace_back(1, 1);
                dirs.emplace_back(1, -1);
                dirs.emplace_back(-1, 1);
                dirs.emplace_back(-1, -1);
            }
            if (piece->kind == PieceKind::Rook || piece->kind == PieceKind::Queen) {
                dirs.emplace_back(1, 0);
                dirs.emplace_back(-1, 0);
                dirs.emplace_back(0, 1);
                dirs.emplace_back(0, -1);
            }

            for (const auto& dir : dirs) {
                const auto line = collectSlidingMoves(square, dir.first, dir.second);
                moves.insert(moves.end(), line.begin(), line.end());
            }
            break;
        }

        case PieceKind::King:
            for (int dRow = -1; dRow <= 1; ++dRow) {
                for (int dCol = -1; dCol <= 1; ++dCol) {
                    if (dRow == 0 && dCol == 0) {
                        continue;
                    }
                    pushTarget({square.row + dRow, square.col + dCol});
                }
            }
            break;
    }

    return moves;
}

/**
 * @brief Applies move with minimal checks.
 */
bool Board::apply(const Move& move) {
    if (!isInside(move.from) || !isInside(move.to)) {
        return false;
    }
    const auto moving = pieceAt(move.from);
    if (!moving.has_value()) {
        return false;
    }

    applyUnchecked(move);
    return true;
}

/**
 * @brief Applies without validation and assumes coordinates are valid.
 */
void Board::applyUnchecked(const Move& move) {
    const auto moving = pieceAt(move.from);
    if (!moving.has_value()) {
        return;
    }

    Piece updated = *moving;
    if (updated.kind == PieceKind::Pawn) {
        const bool promotion =
            (updated.side == Side::White && move.to.row == 0) ||
            (updated.side == Side::Black && move.to.row == 7);
        if (promotion) {
            updated.kind = PieceKind::Queen;
        }
    }

    cells_[move.from.row][move.from.col].reset();
    cells_[move.to.row][move.to.col] = updated;
}

/**
 * @brief Serializes square coordinates into algebraic notation.
 */
std::string Board::toAlgebraic(const Square& square) const {
    if (!isInside(square)) {
        return "";
    }
    std::string out;
    out.push_back(static_cast<char>('a' + square.col));
    out.push_back(static_cast<char>('8' - square.row));
    return out;
}

/**
 * @brief Serializes move into short notation.
 */
std::string Board::moveToAlgebraic(const Move& move) const {
    return toAlgebraic(move.from) + toAlgebraic(move.to);
}

/**
 * @brief Parses short move notation into internal coordinates.
 */
std::optional<Move> Board::moveFromAlgebraic(const std::string& text) const {
    if (text.size() != 4) {
        return std::nullopt;
    }

    auto decode = [](char file, char rank) -> std::optional<Square> {
        if (file < 'a' || file > 'h' || rank < '1' || rank > '8') {
            return std::nullopt;
        }
        return Square{static_cast<int>('8' - rank), static_cast<int>(file - 'a')};
    };

    const auto from = decode(text[0], text[1]);
    const auto to = decode(text[2], text[3]);
    if (!from.has_value() || !to.has_value()) {
        return std::nullopt;
    }
    return Move{*from, *to};
}

/**
 * @brief Builds compact FEN-like state key.
 */
std::string Board::toStateKey(Side sideToPlay) const {
    std::string state;
    int emptyRun = 0;

    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const auto piece = cells_[row][col];
            if (!piece.has_value()) {
                ++emptyRun;
                continue;
            }

            if (emptyRun > 0) {
                state += std::to_string(emptyRun);
                emptyRun = 0;
            }

            const auto& proto = PieceRegistry::get(piece->kind);
            char symbol = proto.notation();
            if (piece->side == Side::Black) {
                symbol = static_cast<char>(std::tolower(symbol));
            }
            state.push_back(symbol);
        }

        if (emptyRun > 0) {
            state += std::to_string(emptyRun);
            emptyRun = 0;
        }
        if (row != kBoardSide - 1) {
            state.push_back('/');
        }
    }

    state.push_back(':');
    state.push_back(sideToPlay == Side::White ? 'w' : 'b');
    return state;
}

/**
 * @brief Exposes read-only board data.
 */
const Board::Grid& Board::grid() const {
    return cells_;
}

// ---------------------------------------------------------------------------
// Game lifecycle
// ---------------------------------------------------------------------------

/**
 * @brief Starts with White to move and an empty outcome.
 */
Game::Game()
    : turn_(Side::White), outcome_(Outcome::InProgress) {}

/**
 * @brief Resets board and match metadata.
 */
void Game::reset() {
    board_.reset();
    turn_ = Side::White;
    outcome_ = Outcome::InProgress;
}

Board& Game::board() {
    return board_;
}

const Board& Game::board() const {
    return board_;
}

Side Game::turn() const {
    return turn_;
}

void Game::setTurn(Side side) {
    turn_ = side;
}

/**
 * @brief Finds king square for one side.
 */
Vec2<int> Game::findKing(Side side) const {
    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const auto piece = board_.pieceAt({row, col});
            if (piece.has_value() && piece->side == side && piece->kind == PieceKind::King) {
                return {row, col};
            }
        }
    }
    throw std::runtime_error("king not found on board");
}

/**
 * @brief Checks attacks generated by opponent pseudo-moves.
 */
bool Game::isSquareAttacked(const Vec2<int>& square, Side bySide) const {
    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const auto piece = board_.pieceAt({row, col});
            if (!piece.has_value() || piece->side != bySide) {
                continue;
            }

            const Vec2<int> from{row, col};
            const auto pseudo = board_.pseudoLegalMovesFrom(from);
            for (const auto& move : pseudo) {
                if (move.to == square) {
                    return true;
                }
            }
        }
    }
    return false;
}

/**
 * @brief Returns true if move leaves own king attacked.
 */
bool Game::wouldExposeKing(const Move& move, Side movingSide) const {
    Board after = board_;
    after.apply(move);

    const Vec2<int> kingPos = [&]() {
        for (int row = 0; row < kBoardSide; ++row) {
            for (int col = 0; col < kBoardSide; ++col) {
                const auto piece = after.pieceAt({row, col});
                if (piece.has_value() && piece->side == movingSide && piece->kind == PieceKind::King) {
                    return Vec2<int>{row, col};
                }
            }
        }
        return Vec2<int>{-1, -1};
    }();

    if (kingPos.row < 0 || kingPos.col < 0) {
        return true;
    }

    // Reuse attack test in a temporary board context.
    Game probe;
    probe.board_ = after;
    return probe.isSquareAttacked(kingPos, opposite(movingSide));
}

/**
 * @brief Returns legal moves from a square for current side and king safety.
 */
std::vector<Move> Game::legalMovesFrom(const Vec2<int>& square) const {
    const auto piece = board_.pieceAt(square);
    if (!piece.has_value() || piece->side != turn_) {
        return {};
    }

    std::vector<Move> out;
    const auto pseudo = board_.pseudoLegalMovesFrom(square);
    for (const auto& move : pseudo) {
        if (!wouldExposeKing(move, turn_)) {
            out.push_back(move);
        }
    }
    return out;
}

/**
 * @brief Checks if a move is legal in current game context.
 */
bool Game::isLegalMove(const Move& move) const {
    const auto piece = board_.pieceAt(move.from);
    if (!piece.has_value() || piece->side != turn_) {
        return false;
    }

    const auto pseudo = board_.pseudoLegalMovesFrom(move.from);
    for (const auto& candidate : pseudo) {
        if (candidate == move) {
            return !wouldExposeKing(candidate, turn_);
        }
    }
    return false;
}

/**
 * @brief Enumerates all legal moves for one side.
 */
std::vector<Move> Game::allLegalMoves(Side side) const {
    std::vector<Move> result;
    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const auto piece = board_.pieceAt({row, col});
            if (!piece.has_value() || piece->side != side) {
                continue;
            }

            const auto pseudo = board_.pseudoLegalMovesFrom({row, col});
            for (const auto& move : pseudo) {
                if (!wouldExposeKing(move, side)) {
                    result.push_back(move);
                }
            }
        }
    }
    return result;
}

/**
 * @brief Applies a legal move and updates game state outcome.
 */
bool Game::play(const Move& move) {
    if (outcome_ != Outcome::InProgress) {
        return false;
    }

    if (!isLegalMove(move)) {
        return false;
    }

    board_.applyUnchecked(move);
    turn_ = opposite(turn_);

    if (isCheckmate(Side::White)) {
        outcome_ = Outcome::BlackWin;
    } else if (isCheckmate(Side::Black)) {
        outcome_ = Outcome::WhiteWin;
    } else if (isStalemate(Side::White) || isStalemate(Side::Black)) {
        outcome_ = Outcome::Draw;
    } else {
        outcome_ = Outcome::InProgress;
    }

    return true;
}

/**
 * @brief Checks whether side king is under attack.
 */
bool Game::isInCheck(Side side) const {
    return isSquareAttacked(findKing(side), opposite(side));
}

/**
 * @brief Checks checkmate condition.
 */
bool Game::isCheckmate(Side side) const {
    return isInCheck(side) && allLegalMoves(side).empty();
}

/**
 * @brief Checks stalemate condition.
 */
bool Game::isStalemate(Side side) const {
    return !isInCheck(side) && allLegalMoves(side).empty();
}

/**
 * @brief True when match is not InProgress.
 */
bool Game::isFinished() const {
    return outcome_ != Outcome::InProgress;
}

Game::Outcome Game::outcome() const {
    return outcome_;
}

/**
 * @brief Human status for HUD and logs.
 */
std::string Game::statusText() const {
    if (outcome_ == Outcome::WhiteWin) {
        return "blancs gagnants";
    }
    if (outcome_ == Outcome::BlackWin) {
        return "noirs gagnants";
    }
    if (outcome_ == Outcome::Draw) {
        return "match nul";
    }

    if (isInCheck(turn_)) {
        return (turn_ == Side::White ? "tour blanc : \u00e9chec" : "tour noir : \u00e9chec");
    }

    return turn_ == Side::White ? "tour des blancs" : "tour des noirs";
}

} // namespace chess

# Use a private directory. A failed run leaves its artifacts available for diagnosis.
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef nonce)
set(work "${CMAKE_CURRENT_BINARY_DIR}/search-recovery-${nonce}")
if(EXISTS "${work}" OR IS_SYMLINK "${work}")
    message(FATAL_ERROR "Expected a new recovery test directory: ${work}")
endif()
file(MAKE_DIRECTORY "${work}")

function(probe mode expected)
    execute_process(COMMAND "${PROBE}" "${mode}" WORKING_DIRECTORY "${work}"
                    RESULT_VARIABLE result TIMEOUT 25)
    if(NOT "${result}" STREQUAL "${expected}")
        message(FATAL_ERROR "${mode} returned ${result}, expected ${expected} in ${work}")
    endif()
endfunction()

# Even when no replacement ever commits, interrupted builds must not accumulate.
foreach(attempt RANGE 1 2)
    probe(--interrupt 73)
    file(GLOB pending "${work}/parts.faiss/gen-*/CURRENT.next")
    list(LENGTH pending count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "Attempt ${attempt} left ${count} unpublished generations in ${work}")
    endif()
    if(DEFINED previous AND EXISTS "${previous}")
        message(FATAL_ERROR "Abandoned payload retained at ${previous}")
    endif()
    get_filename_component(previous "${pending}" DIRECTORY)
endforeach()

# A crashed candidate with unrecognized files must stay intact.
file(WRITE "${previous}/user.txt" "keep")
probe(--resume 0)
if(NOT EXISTS "${previous}/user.txt" OR NOT EXISTS "${previous}/index.faiss")
    message(FATAL_ERROR "Removed files from a candidate with unknown content")
endif()
file(REMOVE_RECURSE "${work}")
